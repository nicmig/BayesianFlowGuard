# Copyright (C) 2026 Niclas Flehmig <niclas.flehmig@ntnu.no>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Config-driven training for ContinuousBFN.

Usage (from the repository root):

    python bayesian_flow_networks/examples/cnt_data_xunet.py \
        --config bayesian_flow_networks/configs/xunet/cifar10_xunet.yaml

"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from torch_bfn.bfn import ContinuousBFN
from torch_bfn.data import get_time_series_loaders
from torch_bfn.utils import str_to_torch_dtype, EMA, quantize
from torch_bfn.utils_train import load_config, build_model_from_config


def image_transform(x, num_bins=256):
    """Transform image to [-1, 1] range with optional quantization."""
    # x is in [0, 1] from ToTensor, convert to [-1, 1]
    x = (x * 2) - 1
    # Quantize to discrete bins (helps with BFN training)
    x = quantize(x, num_bins)
    return x

def back_transform(x: th.Tensor) -> th.Tensor:
    """Transform from [-1, 1] back to [0, 1]."""
    x = x * 0.5 + 0.5
    return th.clamp(x, 0, 1)

def get_loaders(dataset: str, batch_size: int, eval_batch_size: int, num_workers: int, quantize_bins: int):
    """Returns (train_loader, test_loader) for the configured dataset."""
    transform = transforms.Compose([
        transforms.ToTensor(),  # [0, 1]
        transforms.Lambda(lambda x: image_transform(x, num_bins=quantize_bins))
    ])
    cls = {"mnist": datasets.MNIST, "cifar": datasets.CIFAR10}[dataset]
    trainset = cls(root='./data', train=True, download=True, transform=transform)
    testset = cls(root='./data', train=False, download=True, transform=transform)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(testset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader

def dcn(x: th.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().transpose(1, 2, 0)

def plot_samples(samples: th.Tensor, fpath: str = "outputs/samples_xunet.png"):
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(n * 4, 4), dpi=150)
    if n == 1:
        axes = [axes]

    for i in range(n):
        if samples[i].size(0) == 3: # for color images
            sample = (samples[i] + 1) / 2 * 255
            sample = sample.permute(1, 2, 0)
        # Handle grayscale (H, W) vs RGB (H, W, 3)
        if samples[i].ndim == 3 and samples[i].shape[0] == 1:
            sample = samples[i].squeeze(0)  # Remove channel dim for grayscale
        axes[i].imshow(sample.cpu().detach().numpy().astype(np.uint8), cmap='gray' if sample.ndim == 2 else None)
        axes[i].axis('off')

    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()
    print(f"Saved samples to {fpath}")

def evaluate(ema_model: nn.Module, test_loader: DataLoader, device: th.device, dtype, sigma_1: float, min_loss_var: float = -1) -> float:
    model_to_eval = ema_model
    model_to_eval.eval()
    total_loss = 0.0
    total_batches = 0
    with th.no_grad():
        for batch in test_loader:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model_to_eval.loss(X, sigma_1=sigma_1, min_loss_var=min_loss_var)
            total_loss += loss.item()
            total_batches += 1
    model_to_eval.train()
    return total_loss / total_batches

def train(
        model: ContinuousBFN,
        train_loader: DataLoader,
        test_loader: DataLoader,
        train_cfg: dict,
        output_cfg: dict,
        dataset_name: str,
):
    device = th.device(train_cfg["device"])
    dtype = str_to_torch_dtype(train_cfg["dtype"])
    epochs = train_cfg["epochs"]
    sigma_1 = train_cfg["sigma_1"]
    min_loss_var = train_cfg.get("min_loss_var", -1)  # optional clamp on the loss denominator (-1 = off)
    n_timesteps = train_cfg["n_timesteps"]
    max_patience = train_cfg["max_patience"]
    samples_dir = output_cfg["samples_output_dir"]
    saved_model_path = output_cfg["saved_model_path"]
    model_name = output_cfg["model"]

    model.to(device, dtype)
    model.train()
    ema = EMA(0.9999)
    ema.register(model)
    opt = th.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        betas=(0.9, 0.99),
    )

    best_eval_loss = float('inf')
    loss_eval = []
    loss_train = []
    no_improve_count = 0
    history_path = os.path.join(samples_dir, f"loss_history_{dataset_name}.csv")
    os.makedirs(samples_dir, exist_ok=True)

    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_losses = []
        for batch in pbar:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model.loss(X, sigma_1=sigma_1, min_loss_var=min_loss_var)
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            ema.update(model)
            epoch_losses.append(loss.item())
            pbar.set_postfix({"loss": loss.item()})

        avg_train_loss = sum(epoch_losses) / len(epoch_losses)

        # evaluate on the test set
        eval_loss = evaluate(ema.ema_copy(model), test_loader, device, dtype, sigma_1, min_loss_var)
        loss_eval.append(eval_loss)
        loss_train.append(avg_train_loss)
        print(f"Epoch {epoch+1} - Train: {avg_train_loss:.4f}, Eval: {eval_loss:.4f}")

        # persist loss history every epoch (safe against crashes/early stopping)
        with open(history_path, "w") as f:
            f.write("epoch,train_loss,eval_loss\n")
            for i, (tl, el) in enumerate(zip(loss_train, loss_eval), start=1):
                f.write(f"{i},{tl:.6f},{el:.6f}\n")

        # periodic samples with the ODE sampler, independent of improvement
        if (epoch + 1) % 30 == 0:
            ema_model = ema.ema_copy(model)
            samples = ema_model.ode_sample(n_samples=9, sigma_1=sigma_1, n_timesteps=n_timesteps)
            plot_samples(samples, os.path.join(samples_dir, f"samples_{model_name}_{dataset_name}_epoch{epoch+1:03d}.png"))

        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            no_improve_count = 0
            os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)
            th.save(ema.state_dict(), saved_model_path)
            print(f"Saved best model at epoch {epoch+1} with loss {eval_loss:.4f}")
            # Use EMA model for sampling
            ema_model = ema.ema_copy(model)
            samples = ema_model.ode_sample(n_samples=9, sigma_1=sigma_1, n_timesteps=n_timesteps)
            plot_samples(samples, os.path.join(samples_dir, f"samples_{model_name}_{dataset_name}_{epoch:03d}.png"))
        else:
            no_improve_count += 1
            if no_improve_count >= max_patience:
                print(f"No improvement for {max_patience} epochs. Early stopping triggered.")
                break

    plt.figure(figsize=(10, 5))
    plt.plot(loss_eval, label='eval')
    plt.plot(loss_train, label='train')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Over Time')
    plt.legend()
    os.makedirs(samples_dir, exist_ok=True)
    plt.savefig(os.path.join(samples_dir, f'validation_loss_{model_name}_{dataset_name}.png'))
    plt.close()

    # write the evaluation losses to a text file
    loss_filepath = os.path.join(samples_dir, f"epoch_losses_{model_name}_{dataset_name}.txt")
    with open(loss_filepath, "w") as f:
        for epoch, l in enumerate(loss_eval, start=1):
            f.write(f"Epoch {epoch}: {l:.6f}\n")
    print(f"Saved epoch losses to {loss_filepath}")

def main():
    parser = argparse.ArgumentParser(description="Config-driven ContinuousBFN training")
    parser.add_argument("--config", default="bayesian_flow_networks/configs/unet_vdm/mnist_unetVDM.yaml", type=str, help="path to the YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = cfg["training"]
    arch_cfg = cfg["model"]["architecture"]
    dataset_name = train_cfg["dataset"]

    device = train_cfg["device"] if th.cuda.is_available() else "cpu"
    train_cfg = {**train_cfg, "device": device}
    sigma_1 = train_cfg["sigma_1"]

    print(f"Training on {dataset_name} with config {args.config}")
    print(f"Using device: {device}")
    print(f"sigma_1 = {sigma_1}")

    net = build_model_from_config(args.config)
    model = ContinuousBFN(
        dim=(arch_cfg["channels"], arch_cfg["image_size"], arch_cfg["image_size"]),
        net=net,
        device_str=device,
        dtype_str=train_cfg["dtype"],
    )
    print("Num params: ", sum(p.numel() for p in model.parameters()))

    data_cfg = cfg.get("data", {})
    modality = data_cfg.get("modality", "image")
    if modality == "image":
        train_loader, test_loader = get_loaders(
            dataset=dataset_name,
            batch_size=train_cfg["batch_size"],
            eval_batch_size=train_cfg["eval_batch_size"],
            num_workers=train_cfg["num_workers"],
            quantize_bins=train_cfg.get("quantize_bins", 256),
        )
        calibration_loader, modality_transform = None, None
    elif modality == "time_series":
        train_loader, test_loader, calibration_loader, modality_transform = get_time_series_loaders(data_cfg, train_cfg)
    else:
        raise ValueError(f"Unsupported data modality: {modality}")

    if modality_transform is not None:
        channels, height, width = modality_transform.output_shape
        expected = (arch_cfg["channels"], arch_cfg["image_size"], arch_cfg["image_size"])
        if (channels, height, width) != expected:
            raise ValueError(f"Transform output {(channels, height, width)} does not match model input {expected}.")
        transform_path = cfg["output"].get(
            "transform_path", f"{cfg['output']['saved_model_path']}.transform.pt"
        )
        modality_transform.save(transform_path)
        print(f"Saved fitted modality transform to {transform_path}")
        print(f"Calibration windows: {len(calibration_loader.dataset)}")

    # Test sampling before training
    print("Testing sampling before training...")
    samples = model.ode_sample(n_samples=3, sigma_1=sigma_1, n_timesteps=20)
    plot_samples(samples, os.path.join(cfg["output"]["samples_output_dir"], f"samples_{dataset_name}_before_training.png"))

    # Train
    train(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        train_cfg=train_cfg,
        output_cfg=cfg["output"],
        dataset_name=dataset_name,
    )

    print("Training completed!")

if __name__ == "__main__":
    main()
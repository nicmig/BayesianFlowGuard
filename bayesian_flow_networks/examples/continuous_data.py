import os
import torch as th
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch import nn
from tqdm import tqdm

from torch_bfn.bfn import ContinuousBFN
from torch_bfn.utils import str_to_torch_dtype, EMA
from torch_bfn.utils_train import build_model_from_config, load_config


# Define transformations - CIFAR10 images are 32x32 RGB
transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Define transformations - MNIST images are 28x28 grayscale
transform_mnist = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def back_transform(x):
    x = x * 0.5 + 0.5
    return th.clamp(x, 0, 1)

def get_CIFAR(batch_size: int) -> DataLoader:
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_cifar)
    return DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8)

def get_MNIST(batch_size: int) -> DataLoader:
    trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)
    return DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8)

def get_CIFAR_test(batch_size: int) -> DataLoader:
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar)
    return DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

def get_MNIST_test(batch_size: int) -> DataLoader:
    testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)
    return DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

def dcn(x: th.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().transpose(1, 2, 0)

def plot_samples(samples: th.Tensor, fpath: str = "outputs/samples.png"):
    n = len(samples)
    fig, ax = plt.subplots(1, n, figsize=(n * 4, 4), dpi=150)
    if n == 1:
        ax.imshow(dcn(back_transform(samples[0])))
    else:
        for i in range(n):
            ax[i].imshow(dcn(back_transform(samples[i])))
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    plt.tight_layout()
    plt.savefig(fpath)
    plt.close()

def evaluate(model: ContinuousBFN, ema_model: nn.Module, test_loader: DataLoader, device: th.device, dtype) -> float:
    model_to_eval = ema_model
    model_to_eval.eval()
    total_loss = 0.0
    total_batches = 0
    with th.no_grad():
        for batch in test_loader:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model_to_eval.loss(X, sigma_1=1e-3)
            total_loss += loss.item()
            total_batches += 1
    model.train()
    return total_loss / total_batches

def train(
        model: ContinuousBFN,
        train_loader: DataLoader,
        epochs: int,
        device_str: str,
        dtype_str: str,
        learning_rate: float,
        n_timesteps: int,
        test_loader: DataLoader,
        max_patience: int
):
    device = th.device(device_str)
    dtype = str_to_torch_dtype(dtype_str)
    model.to(device, dtype)
    model.train()
    ema = EMA(0.99)
    ema.register(model)
    opt = th.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01, betas=(0.9, 0.99))
    
    best_eval_loss = float('inf')
    loss_eval = []
    no_improve_count = 0

    for epoch in range(epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model.loss(X, sigma_1=1e-3)
            opt.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            pbar.set_postfix({"loss": loss.item()})
            

        # evaluate on the test set
        eval_loss = evaluate(model, ema.ema_copy(model), test_loader, device, dtype)
        loss_eval.append(eval_loss)
        print(f"Epoch {epoch+1} evaluation loss: {eval_loss:.4f}")

        
        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            no_improve_count = 0
            os.makedirs('saved_models', exist_ok=True)
            th.save(ema.state_dict(),"saved_models/best_ema_model.pt")
            print(f"Saved best model at epoch {epoch+1} with loss {eval_loss:.4f}")
            samples = model.sample(5, sigma_1=1e-3, n_timesteps=n_timesteps)
            plot_samples(samples, f"outputs/samples_{epoch:03d}.png")
        else:
            no_improve_count += 1
            if no_improve_count >= max_patience:
                print(f"No improvement for {max_patience} epochs after epoch 20. Early stopping triggered.")
                break
                    
            
    plt.figure(figsize=(10, 5))
    plt.plot(loss_eval)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Validation Loss Over Time')
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/validation_loss.png')
    plt.close()

    # write the evaluation losses to a text file
    loss_filepath = "outputs/epoch_losses.txt"
    os.makedirs(os.path.dirname(loss_filepath), exist_ok=True)
    with open(loss_filepath, "w") as f:
        for epoch, l in enumerate(loss_eval, start=1):
            f.write(f"Epoch {epoch}: {l:.6f}\n")
    print(f"Saved epoch losses to {loss_filepath}")

def main(cfg, dim):

    net = build_model_from_config(cfg)
    cfg = load_config(cfg)
    train_cfg = cfg["training"]
    arch_cfg = cfg["model"]["architecture"]

    if train_cfg["dataset"] == "mnist":
        train_loader = get_MNIST(train_cfg["batch_size"])
        test_loader = get_MNIST_test(train_cfg["batch_size"])
        
    elif train_cfg["dataset"] == "cifar":
        train_loader = get_CIFAR(train_cfg["batch_size"])
        test_loader = get_CIFAR_test(train_cfg["batch_size"])


    model = ContinuousBFN(
        dim=dim,
        net=net,
        device_str=train_cfg["device"],
        dtype_str=train_cfg["dtype"]
    )

    samples = model.sample(5, sigma_1=1e-3, n_timesteps=train_cfg["n_timesteps"])
    plot_samples(samples)

    train(
        model=model,
        train_loader=train_loader,
        epochs=train_cfg["epochs"],
        device_str=train_cfg["device"],
        dtype_str=train_cfg["dtype"],
        learning_rate=train_cfg["learning_rate"],
        n_timesteps=train_cfg["n_timesteps"],
        test_loader=test_loader,
        max_patience=train_cfg["max_patience"]
    )

if __name__ == "__main__":
    cfg_file = "bayesian_flow_networks/configs/mnist_cts.yaml"
    dim = (1, 28, 28)
    main(cfg_file, dim)
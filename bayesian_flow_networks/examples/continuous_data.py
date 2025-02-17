import os
import argparse
import torch as t
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch_bfn.networks import classicUNet, FourierImageInputAdapter, OutputAdapter, UNetVDM
from torch_bfn.bfn import ContinuousBFN
from torch_bfn.utils import str_to_torch_dtype, EMA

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
    return t.clamp(x, 0, 1)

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

def dcn(x: t.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy().transpose(1, 2, 0)

def plot_samples(samples: t.Tensor, fpath: str = "outputs/samples.png"):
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

def evaluate(model: ContinuousBFN, test_loader: DataLoader, device: t.device, dtype) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with t.no_grad():
        for batch in test_loader:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model.loss(X, sigma_1=1e-3)
            total_loss += loss.item()
            total_samples += X.size(0)
    model.train()
    return total_loss / total_samples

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
    device = t.device(device_str)
    dtype = str_to_torch_dtype(dtype_str)
    model.to(device, dtype)
    model.train()
    ema = EMA(0.99)
    ema.register(model)
    opt = t.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01, betas=(0.9, 0.98))
    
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
            t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            pbar.set_postfix({"loss": loss.item()})
            

        # evaluate on the test set
        eval_loss = evaluate(model, test_loader, device, dtype)
        loss_eval.append(eval_loss)
        print(f"Epoch {epoch+1} evaluation loss: {eval_loss:.4f}")

        
        if eval_loss < best_eval_loss:
            best_eval_loss = eval_loss
            no_improve_count = 0
            os.makedirs('saved_models', exist_ok=True)
            t.save({
                'epoch': epoch+1,
                'model_state_dict': model.state_dict(),
                'loss': eval_loss,
                'learning_rate': learning_rate
            }, "saved_models/best_model.pt")
            print(f"Saved best model at epoch {epoch+1} with loss {eval_loss:.4f}")
            samples = model.sample(5, sigma_1=1e-6, n_timesteps=n_timesteps)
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
    os.makedirs('bayesian_flow_networks/outputs', exist_ok=True)
    plt.savefig('bayesian_flow_networks/outputs/validation_loss.png')
    plt.close()

    # write the evaluation losses to a text file
    loss_filepath = "bayesian_flow_networks/outputs/epoch_losses.txt"
    os.makedirs(os.path.dirname(loss_filepath), exist_ok=True)
    with open(loss_filepath, "w") as f:
        for epoch, l in enumerate(loss_eval, start=1):
            f.write(f"Epoch {epoch}: {l:.6f}\n")
    print(f"Saved epoch losses to {loss_filepath}")

def main():
    parser = argparse.ArgumentParser(description="Run training in Docker with dataset selection.")
    parser.add_argument("--dataset", type=str, choices=["mnist", "cifar"], default="mnist", help="Dataset to use")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate for the optimizer")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device string, e.g. cuda:0 or cpu")
    parser.add_argument("--dtype", type=str, default="float32", help="Data type for training")
    parser.add_argument("--n_timesteps", type=int, default=20, help="Number of timesteps for sampling")
    parser.add_argument("--max_patience", type=int, default=20, help="Max epochs to wait without improvement after epoch 20")

    args = parser.parse_args()

    if args.dataset == "mnist":
        train_loader = get_MNIST(args.batch_size)
        test_loader = get_MNIST_test(args.batch_size)
        image_size = 28
        in_channels = 1
        input_adapter = FourierImageInputAdapter(input_channels=1, input_shape=[28, 28],
                                                   output_height=1, add_mask=False, add_pos_feats=False)
        output_adapter = OutputAdapter(input_height=129, output_channels=1, output_height=1)
        net = UNetVDM(
            input_adapter=input_adapter,
            output_adapter=output_adapter,
            embedding_dim=128,
            input_channels=1,
            n_blocks=32,
            norm_groups=32,
            image_size=28,
        )
    elif args.dataset == "cifar":
        train_loader = get_CIFAR(args.batch_size)
        test_loader = get_CIFAR_test(args.batch_size)
        image_size = 32
        in_channels = 3
        input_adapter = FourierImageInputAdapter(input_channels=3, input_shape=[32, 32],
                                                   output_height=1, add_mask=False, add_pos_feats=False)
        net = classicUNet(
            input_adapter=input_adapter,
            image_size=32,
            in_channels=3,
            out_channels=3,
            num_res_blocks=3,
            dropout=0.2
        )

    model = ContinuousBFN(
        dim=(in_channels, image_size, image_size),
        net=net,
        device_str=args.device,
        dtype_str=args.dtype
    )

    samples = model.sample(1, sigma_1=1e-3, n_timesteps=args.n_timesteps)
    plot_samples(samples, "bayesian_flow_networks/outputs/initial_samples.png")

    train(
        model=model,
        train_loader=train_loader,
        epochs=args.epochs,
        device_str=args.device,
        dtype_str=args.dtype,
        learning_rate=args.learning_rate,
        n_timesteps=args.n_timesteps,
        test_loader=test_loader,
        max_patience=args.max_patience
    )

if __name__ == "__main__":
    main()
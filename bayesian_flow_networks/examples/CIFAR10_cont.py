import os
import torch as t
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch_bfn.networks import classicUNet
from torch_bfn.bfn import ContinuousBFN
from torch_bfn.utils import str_to_torch_dtype, EMA

# Define transformations - CIFAR10 images are 32x32 RGB
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def get_CIFAR() -> DataLoader:
    # Load CIFAR10 training and test sets
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    # Create data loaders
    batch_size = 32
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader

def dcn(x: t.Tensor) -> np.ndarray:
    return x.squeeze(0).detach().cpu().numpy()


def plot_samples(samples: t.Tensor, fpath: str = "outputs/mnist_samples.png"):
    n = len(samples)
    fig, ax = plt.subplots(1, n, figsize=(n * 4, 4), dpi=150)
    for i in range(n):
        ax[i].imshow(dcn(samples[i]))
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    plt.tight_layout()
    plt.savefig(fpath)
    # plt.show()
    plt.close()

def train(
        model: ContinuousBFN,
        train_loader: DataLoader,
        epochs: int = 200,
        device_str: str = "cuda:0",
        dtype_str: str = "float32",
):
    device = t.device(device_str)
    dtype = str_to_torch_dtype(dtype_str)
    ema = EMA(0.99)

    model.to(device, dtype)
    model.train()
    opt = t.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.98)
    )
    ema.register(model)
    if not hasattr(train, 'epoch_losses'):
        train.epoch_losses = []
    
    # Initialize epoch_losses with empty lists for each epoch
    train.epoch_losses = [[] for _ in range(epochs)]
    
    for epoch in range(epochs):
        loss = None
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for batch in pbar:
            X, _ = batch
            X = X.to(device, dtype)
            loss = model.loss(X, sigma_1=1e-3)
            #loss = model.discrete_loss(X, n=20)
            opt.zero_grad()
            loss.backward()
            t.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ema.update(model)
            pbar.set_postfix({"loss": loss.item()})
            train.epoch_losses[epoch].append(loss.item())

    # At the end of training, plot the average losses
    avg_losses = [sum(epoch_loss)/len(epoch_loss) for epoch_loss in train.epoch_losses]
    plt.figure(figsize=(10, 5))
    plt.plot(avg_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.title('Training Loss Over Time')
    plt.savefig('outputs/training_loss.png')
    plt.close()

    if epoch % 10 == 0:
            assert loss is not None
            print(loss.item())
            samples = model.sample(
                1,
                sigma_1=1e-5,
                n_timesteps=20,
            ).squeeze(1)
            plot_samples(samples, f"outputs/mnist_samples_{epoch:03d}.png")


if __name__ == "__main__":
     
    train_loader = get_CIFAR()
    device = "cuda:0"
    dtype = "float32"

    net = classicUNet(
    image_size=32,
    in_channels=3,
    out_channels=3,
    num_res_blocks=3,
    dropout=0.2
    )

    model = ContinuousBFN(
    dim=(3, 32, 32),
    net=net,
    device_str=device,
    dtype_str=dtype
    )

    """samples = model.sample(
        1, sigma_1=1e-5, n_timesteps=20, sampling_strategy="ODE").squeeze(1)
    plot_samples(samples, "bayesian_flow_networks/outputs/initial_mnist_samples.png")"""

    train(
        model=model,
        train_loader=train_loader,
        epochs=5,
        device_str=device,
        dtype_str=dtype,
    )
import os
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
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# Define transformations - MNIST images are 28x28 grayscale
transform_mnist = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # Grayscale normalization
])

def back_transform(x):
    # Undo normalization by multiplying by std and adding mean
    x = x * 0.5 + 0.5
    # Clamp values to valid image range [0,1]
    return t.clamp(x, 0, 1)

def get_CIFAR() -> DataLoader:
    # Load CIFAR10 training and test sets
    trainset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

    # Create data loaders
    batch_size = 32
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader

def get_MNIST() -> DataLoader:
    # Load MNIST training and test sets
    trainset = datasets.MNIST(root='./data', train=True, download=True, transform=transform_mnist)
    testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)

    # Create data loaders
    batch_size = 64
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=8)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    return trainloader

def dcn(x: t.Tensor) -> np.ndarray:
    #return x.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
    return x.detach().cpu().numpy().transpose(1, 2, 0)


def plot_samples(samples: t.Tensor, fpath: str = "outputs/mnist_samples.png"):
    n = len(samples)
    fig, ax = plt.subplots(1, n, figsize=(n * 4, 4), dpi=150)
    if n ==1:
        ax.imshow(dcn(back_transform(samples[0])))
    else:
        for i in range(n):
            ax[i].imshow(dcn(back_transform(samples[i])))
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
        model.parameters(), lr=1e-4, weight_decay=0.01, betas=(0.9, 0.98)
    )
    ema.register(model)
    if not hasattr(train, 'epoch_losses'):
        train.epoch_losses = []
    
    # Initialize epoch_losses with empty lists for each epoch
    train.epoch_losses = [[] for _ in range(epochs)]
    
    for epoch in range(epochs):
        loss = None
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", disable=True)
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
        # Calculate and print average loss for this epoch
        avg_epoch_loss = sum(train.epoch_losses[epoch]) / len(train.epoch_losses[epoch])
        print(f"Epoch {epoch+1} average loss: {avg_epoch_loss:.4f}")
    
        if epoch % 10 == 0:
            assert loss is not None
            print(loss.item())
            samples = model.sample(
                5,
                sigma_1=1e-6,
                n_timesteps=20,
            )
            plot_samples(samples, f"outputs/mnist_samples_{epoch:03d}.png")

    # At the end of training, plot the average losses
    avg_losses = [sum(epoch_loss)/len(epoch_loss) for epoch_loss in train.epoch_losses]
    plt.figure(figsize=(10, 5))
    plt.plot(avg_losses)
    plt.xlabel('Epoch')
    plt.ylabel('Average Loss')
    plt.title('Training Loss Over Time')
    plt.savefig('bayesian_flow_networks/outputs/training_loss.png')
    plt.close()

    


if __name__ == "__main__":
     
    train_loader = get_MNIST()
    device = "cuda:0"
    dtype = "float32"
    input_adapter = FourierImageInputAdapter(input_channels=1, input_shape=[28, 28], output_height=1, add_mask=False, add_pos_feats=False)
    output_adapter = OutputAdapter(input_height=129, output_channels=1, output_height=1)

    """net = classicUNet(
    input_adapter=input_adapter,
    image_size=32,
    in_channels=3,
    out_channels=3,
    num_res_blocks=3,
    dropout=0.2
    )"""

    net = UNetVDM(
        input_adapter=input_adapter,
        output_adapter=output_adapter,
        embedding_dim=128,
        input_channels=1,
        n_blocks=32,
        norm_groups=32,
        image_size=28,
    )

    model = ContinuousBFN(
    dim=(1, 28, 28),
    net=net,
    device_str=device,
    dtype_str=dtype
    )

    samples = model.sample(
        1, sigma_1=1e-3, n_timesteps=20)
    plot_samples(samples, "bayesian_flow_networks/outputs/initial_mnist_samples.png")

    train(
        model=model,
        train_loader=train_loader,
        epochs=200,
        device_str=device,
        dtype_str=dtype,
    )
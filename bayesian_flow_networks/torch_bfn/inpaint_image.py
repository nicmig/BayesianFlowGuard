# inspired by https://github.com/instadeepai/protein-sequence-bfn/blob/main/inpaint.py
import torch as th
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, Callable
from torchtyping import TensorType as Tensor
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
import math
from torch_bfn.networks import UNetVDM
from torch_bfn.utils import sandwich, str_to_torch_dtype, EMA
from torch_bfn.utils_train import build_model_from_config, load_config
import matplotlib.pyplot as plt
import time
import logging


def make_inpaint_fn(
        model: Callable[[Tensor], Tensor],
        num_steps: int = 100,
        num_particles: int = 1024,
        device_str: str = "cpu",
        dtype_str: str = "float32"
) -> Tensor["B"]:
    """ Inpainting function for continuous data and Bayesian Flow Networks

    Returns:
        Tensor: returns inpainted image
    """
    sigma_1 = 1e-6
    t_min = 1e-6
    eps = 1e-8
    x_min = -1.0
    x_max = 1.0
    device = th.device(device_str)
    dtype = str_to_torch_dtype(dtype_str)
    tkwargs = {"device": device, "dtype": dtype}

    def inpaint_fn(x: Tensor, mask: Tensor) -> Tensor:
        """

        Args:
            x (Tensor): observed input (e.g. image), of shape (batch, flatten dim)
            mask (Tensor): mask of the observed input, of same shape as x

        Returns:
            Tensor: inpainted sample from the model, of same shape as input
        """
        def cts_output_prediction(mu: Tensor, t: Tensor, gamma: float) -> Tensor:
            """

            Args:
                mu (Tensor): _description_
                t (Tensor): _description_
                gamma (float): _description_

            Returns:
                Tensor: predicted x of the model
            """
            t = th.ones_like(mu, **tkwargs) * t
            noise = model(mu, t)
            noise = sandwich(noise)
            time_mask = (t < t_min).unsqueeze(-1)
            x_pred = (mu / (gamma + eps)).unsqueeze(-1) - math.sqrt((1. - gamma) / (gamma + eps)) * noise
            x_pred = th.where(time_mask, 0 * x_pred, x_pred)
            return x_pred.squeeze(-1).clip(min=x_min, max=x_max)

        def step_particle(mu: Tensor, gamma: float, alpha: float, t: Tensor, post_var: float, rho: float) -> Tuple[Tensor, Tensor]:
            """
            Returns:
                Tuple[Tensor, Tensor]: new state of mu, logits for greedy SMC
            """
            x_pred = cts_output_prediction(mu, t, gamma)
            mse_loss = (x_pred - x).square()
            logits = (mask * ((math.log(sigma_1) * mse_loss) / post_var)).mean()
            x_pred = th.where(mask==0, x, x_pred)
            std = math.sqrt((1 / (alpha + eps)))
            y = x_pred + std * th.randn_like(x_pred)
            mu = (rho * mu + alpha * y) / (rho + alpha)
            return mu, logits
        
        vectorized_step_particle = th.vmap(step_particle, in_dims=(0, None, None, None, None, None), randomness="different", chunk_size=500)

        with th.inference_mode():
            rho = 1.
            # uniform mu
            mu = th.zeros((num_particles, *x.shape), **tkwargs)

            for i in range(num_steps + 1):
                t = i / num_steps
                post_var = math.pow(sigma_1, 2.0*t)
                gamma = 1 - post_var
                alpha = math.pow(sigma_1, (-2.0 * (i + 1) / num_steps)) * (1 - math.pow(sigma_1, 2.0 / num_steps))
                mu, logits = vectorized_step_particle(mu, gamma, alpha, t, post_var, rho)
                # resample particles
                probs = F.softmax(logits, dim=0)
                indices = Categorical(probs)
                indices_samples = indices.sample((num_particles, ))
                # update rho and mu
                rho = rho + alpha
                mu = mu[indices_samples]
                
            mu_1 = mu[0]
            post_var = math.pow(sigma_1, 2.0)
            gamma = 1 - post_var
            output = cts_output_prediction(mu_1, 1.0, gamma)
            loss = ((x - output).square()).mean()
            #print("I made some nice inpaintings.")
            return output, loss

    return inpaint_fn

def load_samples(dataset: str):
    if dataset == "mnist":
        transform_mnist = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        mnist_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform_mnist)
        samples = DataLoader(mnist_dataset, batch_size=1, shuffle=True, num_workers=2)
    elif dataset == "fashion":
        fashion_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        fashion_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=fashion_transform)
        samples = DataLoader(fashion_dataset, batch_size=1, shuffle=True, num_workers=2)
    elif dataset == "kmnist":
        kmnist_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        kmnist_dataset = datasets.KMNIST(root='./data', train=False, download=True, transform=kmnist_transform)
        samples = DataLoader(kmnist_dataset, batch_size=1, shuffle=True, num_workers=2)
    elif dataset == "cifar10":
        transform_cifar = transforms.Compose([  
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        cifar_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_cifar)
        samples = DataLoader(cifar_dataset, batch_size=1, shuffle=False, num_workers=2)
    elif dataset == "cifar100":
        transform_cifar = transforms.Compose([  
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        cifar100_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=transform_cifar)
        samples = DataLoader(cifar100_dataset, batch_size=1, shuffle=False, num_workers=2)
    else:
        raise ValueError("Unknown dataset. This dataset is not defined or you made a typo.")
    return samples

def back_transform(x: th.Tensor) -> th.Tensor:
    """
    Inverts Normalize((0.5,), (0.5,)): for input in [-1, 1] returns values in [0, 1]
    """
    return (x + 1) / 2

def create_checkerboard_mask(image_size, num_blocks, batch_size, channels=1):
        block_len = int(image_size // num_blocks)
        mask = th.ones((batch_size, channels, num_blocks, num_blocks))
        mask[:,:,1::2,::2] = 0.
        mask[:,:,::2,1::2] = 0.
        mask = mask.repeat_interleave(repeats=block_len,dim=2).repeat_interleave(repeats=block_len,dim=3)
        mask = mask.flatten(start_dim=1)
        return mask.to(device)

if __name__ == "__main__":

    config_file_path = "bayesian_flow_networks/configs/mnist_cts.yaml"
    print("Let's do some inpainting!")
    start_time = time.time()
    # load the config file
    cfg = load_config(config_file_path)
    cfg_inpaint = cfg["inpainting"]
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    # Load model parameters
    model_path = cfg["output"]["saved_model_path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path {model_path} does not exist")
    
    # initiate ema model
    net = build_model_from_config(config_file_path)
    ema = EMA()
    checkpoint = th.load(model_path, weights_only=True, map_location="cpu")
    fixed_checkpoint = {k[len("net."):]: v for k, v in checkpoint.items() if k.startswith("net.")}
    ema.load_state_dict(fixed_checkpoint)
    net = ema.ema_copy(net)
    net.to(device)
    net.eval()

    # preparing the inpainting function
    inpaint_fn = make_inpaint_fn(
        model=net,
        num_steps=cfg_inpaint["num_steps"],
        num_particles=cfg_inpaint["num_particles"],
        device_str="cuda:0",
        dtype_str="float32"
    )

    # load samples
    samples = load_samples(cfg_inpaint["dataset"])
    # Get just one sample
    """sample_batch, _ = next(iter(samples))
    sample_batch = sample_batch.to(device)"""
    # Flatten the sample to match the expected input shape (removing batch dimension)
    #sample = sample_batch.flatten(start_dim=1)
    
    # intitiate mask
    mask = create_checkerboard_mask(cfg_inpaint["image_size"], cfg_inpaint["num_blocks"], batch_size=1)
    inpainted_samples = []
    total_loss = 0.
    # start inpainting
    pbar = tqdm(samples)
    for sample in pbar:
        X, _ = sample
        X = X.to(device)
        inpainted, loss = inpaint_fn(X.flatten(start_dim=1), mask)
        inpainted_samples.append(inpainted)
        total_loss += loss
    end_time = time.time()
    print("Sampling completed.")
    print(f"Inpainting completed in {(end_time - start_time):.2f} seconds.")
    print(f"The loss for this sample is {(total_loss/len(inpainted_samples)):.4f}")
    if cfg_inpaint["plotting_samples"]:
        # reshape images to 28x28 for visualization
        sample_img = back_transform(sample.view(cfg_inpaint["dimensions"]).permute(1, 2, 0)).cpu().numpy()
        mask_img = mask.view(cfg_inpaint["dimensions"])[0].cpu().numpy()
        inpainted_img = back_transform(inpainted.detach().view(cfg_inpaint["dimensions"]).permute(1, 2, 0)).cpu().numpy()
        # create a figure with three subplots
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        # original sample
        axes[0].imshow(sample_img, cmap='gray')
        axes[0].set_title("Original Sample")
        axes[0].axis("off")
        # overlay the mask on the sample.
        axes[1].imshow(sample_img, cmap='gray')
        axes[1].imshow(mask_img, cmap='jet', alpha=0.5)
        axes[1].set_title("Sample with Mask")
        axes[1].axis("off")
        # inpainted sample
        axes[2].imshow(inpainted_img, cmap='gray')
        axes[2].set_title("Inpainted Image")
        axes[2].axis("off")

        plt.tight_layout()
        # save the figure
        plt.savefig("outputs/inpainting_result.png", dpi=300, bbox_inches='tight')
        plt.close(fig)

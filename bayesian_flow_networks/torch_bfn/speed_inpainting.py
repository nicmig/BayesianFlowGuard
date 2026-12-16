# inspired by https://github.com/instadeepai/protein-sequence-bfn/blob/main/inpaint.py
import math
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import matplotlib.pyplot as plt
import torch as th
import torch.nn.functional as F
from torchtyping import TensorType as Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from torch_bfn.utils import sandwich, str_to_torch_dtype, EMA
from torch_bfn.utils_train import build_model_from_config, load_config


@dataclass
class SMCTrace:
    """Pre-resampling diagnostics, each with shape (num_steps - 1, B)."""
    incremental_log_evidence: Tensor
    ess_normalised: Tensor
    weight_entropy: Tensor
    particle_variance: Tensor
    resampled: Tensor


def _effective_sample_size(probs: Tensor) -> Tensor:
    return 1.0 / probs.square().sum(dim=0)


def _weight_entropy(probs: Tensor, log_probs: Tensor) -> Tensor:
    return -(probs * log_probs).sum(dim=0)


def _weighted_particle_variance(particles: Tensor, probs: Tensor) -> Tensor:
    mean = (probs.unsqueeze(-1) * particles).sum(dim=0)
    variance = (probs.unsqueeze(-1) * (particles - mean.unsqueeze(0)).square()).sum(dim=0)
    return variance.mean(dim=-1)


def _resampling_indices(probs: Tensor, resampling_method: str) -> Tensor:
    num_particles, batch_size = probs.shape
    if resampling_method == "multinomial":
        return th.multinomial(probs.T, num_particles, replacement=True).T
    if resampling_method not in ("systematic", "stratified"):
        raise ValueError(
            f"Unknown resampling method {resampling_method!r}; expected multinomial, systematic, or stratified."
        )
    positions = th.arange(num_particles, device=probs.device, dtype=probs.dtype).unsqueeze(0)
    if resampling_method == "systematic":
        noise = th.rand((batch_size, 1), device=probs.device, dtype=probs.dtype)
    else:
        noise = th.rand((batch_size, num_particles), device=probs.device, dtype=probs.dtype)
    positions = (positions + noise) / num_particles
    cumulative = probs.cumsum(dim=0).T.contiguous()
    return th.searchsorted(cumulative, positions).T.clamp(max=num_particles - 1)


@dataclass
class InpaintingResult:
    """Diagnostics of one SMC inpainting run.

    Attributes:
        sample: Final inpainted input, shape (B, D), observed region pinned to x.
        energy: OOD score E(x) = -log_evidence, shape (B,). Higher = more OOD.
        log_evidence: SMC log-evidence estimate, shape (B,), sum of per-step
            log mean particle weights.
        reconstruction_loss: MSE on the hidden (masked) region at t=1, shape (B,).
            Returned as a diagnostic and simple reconstruction-error OOD baseline.
        step_log_weights: Per-step log mean weights, shape (num_steps - 1, B).
        ess: Effective sample size per step, shape (num_steps - 1, B).
        particle_history: Optional particle states after each update, including
            the initial state, shape (num_steps, P, B, D).
        trace: Optional pre-resampling SMC diagnostics.
    """
    sample: Tensor
    energy: Tensor
    log_evidence: Tensor
    reconstruction_loss: Tensor
    step_log_weights: Tensor
    ess: Tensor
    particle_history: Optional[Tensor] = None
    trace: Optional[SMCTrace] = None


def smc_inpaint(
        model: Callable[[Tensor, Tensor], Tensor],
        x: Tensor,
        mask: Tensor,
        num_steps: int = 100,
        num_particles: int = 200,
        sigma_1: float = 1e-3,
        eta: float = 1e-4,
        weight_temp: float = 1.0,
        device_str: str = "cpu",
        dtype_str: str = "float32",
        record_particles: bool = False,
        collect_trace: bool = False,
        resampling_method: str = "multinomial",
) -> InpaintingResult:
    """Sequential Monte Carlo inpainting with configurable non-greedy resampling.

    Particles are weighted by their reconstruction error on the OBSERVED region
    only (mask == 0); the hidden region (mask == 1) is never used for weighting,
    so no ground truth leaks into particle selection. The OOD score is the
    negative SMC log-evidence, E(x) = -sum_steps log(mean_particles w).

    Args:
        model: The BFN network (e.g. UNetVDM), called as model(x, t) with
            flattened x of shape (B, D) and time t of shape (B, 1). Predicts noise.
        x: Input in [-1, 1], shape (B, C, H, W) or (B, D).
        mask: Same shape as x. 1 = hidden (to inpaint), 0 = observed.
        num_steps: Number of Bayesian update steps.
        num_particles: Number of SMC particles.
        sigma_1: Noise schedule endpoint; must match the trained model.
        eta: Initial time for the particle initialization distribution.
        weight_temp: Temperature of the particle weights, log_w = -obs_mse / weight_temp.
        device_str: Torch device.
        dtype_str: Torch dtype name.
        record_particles: Store the initial state and each resampled particle
            state for visualization. Disabled by default to avoid extra memory.
        collect_trace: Collect pre-resampling evidence, normalised ESS, weight
            entropy, particle variance, and resampling indicators. This performs
            arithmetic only and does not consume random numbers.
        resampling_method: Ancestor sampling method: multinomial, systematic, or stratified.

    Returns:
        InpaintingResult with the inpainted sample, energy and diagnostics.
    """
    device = th.device(device_str)
    dtype = str_to_torch_dtype(dtype_str)
    tkwargs = {"device": device, "dtype": dtype}

    x = x.flatten(start_dim=1).to(**tkwargs)  # (B, D)
    mask = mask.flatten(start_dim=1).to(**tkwargs)
    observed = 1.0 - mask
    obs_count = observed.sum(dim=1).clamp(min=1.0)  # (B,)
    hid_count = mask.sum(dim=1).clamp(min=1.0)  # (B,)
    batch_size, dim = x.shape
    min_variance = sigma_1 ** 2

    def predict_x(xt: Tensor, t: Tensor, alpha_t: Tensor, sigma_t: Tensor) -> Tensor:
        """Noise prediction -> x prediction, (B, D) -> (B, D)."""
        noise_pred = model(xt, t)
        if noise_pred.ndim == 4:
            noise_pred = sandwich(noise_pred)
        noise_pred = noise_pred.flatten(start_dim=1)
        x_pred = (xt - sigma_t * noise_pred) / alpha_t
        return x_pred.clip(min=-1.0, max=1.0)

    def step_particle(xt, t, alpha_t, sigma_t, alpha_s, sigma_s, h) -> Tuple[Tensor, Tensor]:
        """One Bayesian update for a single particle; returns new state and log weights."""
        x_pred = predict_x(xt, t, alpha_t, sigma_t)
        # weights use the observed region only, per sample: (B,)
        obs_loss = (observed * (x_pred - x).square()).sum(dim=1) / obs_count
        log_w = -obs_loss / weight_temp  # lower error -> higher weight
        x_pred = th.where(mask == 0, x, x_pred)  # pin observed region
        xt = (sigma_s / sigma_t) * xt - (alpha_s * (th.exp(-h) - 1.)) * x_pred
        return xt, log_w

    vectorized_step = th.vmap(step_particle, in_dims=(0, None, None, None, None, None, None))

    with th.inference_mode():
        # initialization distribution
        gamma = 1 - (min_variance ** eta)
        std = (gamma * (1 - gamma)) ** 0.5
        xt = th.randn((num_particles, batch_size, dim), **tkwargs) * std

        step_log_weights, step_ess = [], []
        trace_ess, trace_entropy, trace_variance, trace_resampled = [], [], [], []
        particle_history = [xt] if record_particles else []
        for i in range(1, num_steps):
            t = (i - 1) / num_steps
            times = th.full((batch_size, 1), t, **tkwargs).clamp(min=0.001, max=1.0)
            s = i / num_steps  # next time step
            post_variance = th.pow(min_variance, times)  # sigma_1^(2t)

            alpha_t = 1 - post_variance
            sigma_t = th.sqrt(alpha_t * (1 - alpha_t))
            alpha_s = 1 - th.pow(min_variance, th.full_like(times, s))
            sigma_s = th.sqrt(alpha_s * (1 - alpha_s))
            lambda_t = th.log(alpha_t) - th.log(sigma_t)
            lambda_s = th.log(alpha_s) - th.log(sigma_s)
            h = lambda_s - lambda_t

            xt, log_w = vectorized_step(xt, times, alpha_t, sigma_t, alpha_s, sigma_s, h)

            # per-step log mean weight (logsumexp for stability), shape (B,)
            log_mean_w = th.logsumexp(log_w, dim=0) - math.log(num_particles)
            step_log_weights.append(log_mean_w)

            # normalise incremental weights before non-greedy resampling
            probs = F.softmax(log_w, dim=0)  # (P, B)
            ess = _effective_sample_size(probs)
            step_ess.append(ess)
            if collect_trace:
                log_probs = F.log_softmax(log_w, dim=0)
                trace_ess.append(ess / num_particles)
                trace_entropy.append(_weight_entropy(probs, log_probs))
                trace_variance.append(_weighted_particle_variance(xt, probs))
                trace_resampled.append(th.ones(batch_size, dtype=th.bool, device=device))
            indices = _resampling_indices(probs, resampling_method)
            xt = th.gather(xt, 0, indices.unsqueeze(-1).expand(-1, -1, dim))
            if record_particles:
                particle_history.append(xt)

        # final prediction at t = 1 from one resampled particle
        t_1 = th.ones((batch_size, 1), **tkwargs)
        post_var_1 = th.full_like(t_1, min_variance)
        alpha_1 = 1 - post_var_1
        sigma_1_t = th.sqrt(alpha_1 * (1 - alpha_1))
        x_pred = predict_x(xt[0], t_1, alpha_1, sigma_1_t)
        x_pred = th.where(mask == 0, x, x_pred)

        reconstruction_loss = (mask * (x_pred - x).square()).sum(dim=1) / hid_count
        log_evidence = th.stack(step_log_weights).sum(dim=0)  # (B,)
        trace = SMCTrace(
            incremental_log_evidence=th.stack(step_log_weights),
            ess_normalised=th.stack(trace_ess),
            weight_entropy=th.stack(trace_entropy),
            particle_variance=th.stack(trace_variance),
            resampled=th.stack(trace_resampled),
        ) if collect_trace else None

    return InpaintingResult(
        sample=x_pred,
        energy=-log_evidence,
        log_evidence=log_evidence,
        reconstruction_loss=reconstruction_loss,
        step_log_weights=th.stack(step_log_weights),
        ess=th.stack(step_ess),
        particle_history=th.stack(particle_history) if record_particles else None,
        trace=trace,
    )


def make_inpaint_fn(
        model: Callable[[Tensor], Tensor],
        num_steps: int = 100,
        num_particles: int = 1024,
        device_str: str = "cpu",
        dtype_str: str = "float32",
        sigma_1: float = 1e-3,
        eta: float = 1e-4,
        weight_temp: float = 1.0,
) -> Callable:
    """Legacy wrapper around smc_inpaint (same interface as the old code).

    Returns:
        Callable: inpaint_fn(x, mask) -> (inpainted sample, full-image scalar MSE).
        For the OOD score and per-step diagnostics, use smc_inpaint directly.
    """

    def inpaint_fn(x: Tensor, mask: Tensor) -> Tuple[Tensor, Tensor]:
        result = smc_inpaint(
            model, x, mask,
            num_steps=num_steps, num_particles=num_particles,
            sigma_1=sigma_1, eta=eta, weight_temp=weight_temp,
            device_str=device_str, dtype_str=dtype_str,
        )
        full_mse = (x.flatten(start_dim=1) - result.sample).square().mean()
        return result.sample, full_mse

    return inpaint_fn

def load_samples(dataset: str):
    if dataset == "mnist":
        transform_mnist = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        mnist_dataset = datasets.MNIST(root='data', train=False, download=True, transform=transform_mnist)
        samples = DataLoader(mnist_dataset, batch_size=1, shuffle=False, num_workers=8)
    elif dataset == "fashion":
        fashion_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        fashion_dataset = datasets.FashionMNIST(root='data', train=False, download=True, transform=fashion_transform)
        samples = DataLoader(fashion_dataset, batch_size=1, shuffle=False, num_workers=8)
    elif dataset == "kmnist":
        kmnist_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
        ])
        kmnist_dataset = datasets.KMNIST(root='data', train=False, download=True, transform=kmnist_transform)
        samples = DataLoader(kmnist_dataset, batch_size=1, shuffle=False, num_workers=8)
    elif dataset == "cifar10":
        transform_cifar = transforms.Compose([  
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        cifar_dataset = datasets.CIFAR10(root='data', train=False, download=True, transform=transform_cifar)
        samples = DataLoader(cifar_dataset, batch_size=1, shuffle=False, num_workers=8)
    elif dataset == "cifar100":
        transform_cifar = transforms.Compose([  
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        cifar100_dataset = datasets.CIFAR100(root='data', train=False, download=True, transform=transform_cifar)
        samples = DataLoader(cifar100_dataset, batch_size=1, shuffle=False, num_workers=2)
    else:
        raise ValueError("Unknown dataset. This dataset is not defined or you made a typo.")
    return samples

def create_checkerboard_mask(image_size, num_blocks: int, batch_size: int, device: th.device, channels: int = 1) -> Tensor:
    """Creates a flattened checkerboard mask; 1 is hidden and 0 is observed.

    image_size can be an int for square images, (H, W), or (C, H, W).
    """
    if isinstance(image_size, int):
        height, width = image_size, image_size
    else:
        dimensions = tuple(image_size)
        if len(dimensions) == 2:
            height, width = dimensions
        elif len(dimensions) == 3:
            channels, height, width = dimensions
        else:
            raise ValueError("image_size must be an int, (H, W), or (C, H, W).")
    if channels < 1 or height < 1 or width < 1 or num_blocks < 1:
        raise ValueError("Image dimensions, channels, and num_blocks must be positive.")
    if height % num_blocks != 0 or width % num_blocks != 0:
        raise ValueError("Image height and width must be divisible by num_blocks.")
    block_height = height // num_blocks
    block_width = width // num_blocks
    mask = th.ones((batch_size, channels, num_blocks, num_blocks))
    mask[:, :, 1::2, ::2] = 0.
    mask[:, :, ::2, 1::2] = 0.
    mask = mask.repeat_interleave(block_height, dim=2).repeat_interleave(block_width, dim=3)
    return mask.flatten(start_dim=1).to(device)

def plot_inpainting_results(
    sample: Tensor,
    mask: Tensor,
    inpainted: Tensor,
    dimensions: list,
    dataset_name: str,
    num_steps: int,
    num_particles: int,
    save_path: str = "outputs",
):
    """
    Plot and save inpainting results showing original, masked, and inpainted images.
    
    Args:
        sample: Original image tensor [B, C*H*W]
        mask: Mask tensor [B, C*H*W]
        inpainted: Inpainted image tensor [B, C*H*W]
        dimensions: List [C, H, W] specifying image dimensions
        dataset_name: Name of the dataset (for filename)
        num_steps: Number of steps used (for filename)
        num_particles: Number of particles used (for filename)
        save_path: Directory to save the plot
    """
    
    # Make sure output directory exists
    os.makedirs(save_path, exist_ok=True)
    
    # Back-transform function to convert normalized tensors to [0,1] range
    def back_transform(x):
        return (x + 1) / 2
    
    # Reshape and transform tensors for visualization
    sample_img = back_transform(sample.view(dimensions).permute(1, 2, 0)).cpu().numpy()
    mask_img = mask.view(dimensions)[0].cpu().numpy()
    inpainted_img = back_transform(inpainted.detach().view(dimensions).permute(1, 2, 0)).cpu().numpy()
    
    # Create figure with three subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original sample
    axes[0].imshow(sample_img, cmap="gray")
    axes[0].set_title("Original Sample")
    axes[0].axis("off")
    
    # Overlay mask on sample
    axes[1].imshow(sample_img, cmap="gray")
    axes[1].imshow(mask_img, cmap="jet", alpha=0.5)
    axes[1].set_title("Sample with Mask")
    axes[1].axis("off")
    
    # Inpainted sample
    axes[2].imshow(inpainted_img, cmap="gray")
    axes[2].set_title("Inpainted Image")
    axes[2].axis("off")
    
    plt.tight_layout()
    
    filename = f"inpainting_{dataset_name}_{num_steps}_{num_particles}_result.png"
    
    # Save the figure
    plt.savefig(os.path.join(save_path, filename), bbox_inches='tight')
    plt.close(fig)
    
    return fig


if __name__ == "__main__":

    # test the inpainting here

    config_file_path = "bayesian_flow_networks/configs/unet_vdm/mnist_unetVDM.yaml"
    print("Let's do some inpainting!")
    # load the config file
    cfg = load_config(config_file_path)
    cfg_inpaint = cfg["inpainting"]
    device = th.device("cuda:0" if th.cuda.is_available() else "cpu")
    # Load model parameters
    model_path = cfg["output"]["saved_model_path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path {model_path} does not exist")
    
    # initiate ema model if there is a ema model
    net = build_model_from_config(config_file_path)
    if cfg_inpaint["modeltype"] == "ema":
        ema = EMA()
        checkpoint = th.load(model_path, weights_only=True, map_location="cpu")
        fixed_checkpoint = {k[len("net."):]: v for k, v in checkpoint.items() if k.startswith("net.")}
        ema.load_state_dict(fixed_checkpoint)
        net = ema.ema_copy(net)
        net.to(device)
        net.eval()
    else:
        checkpoint = th.load(model_path, weights_only=True, map_location="cpu")
        fixed_checkpoint = {k[len("net."):]: v for k, v in checkpoint.items() if k.startswith("net.")}
        net.load_state_dict(fixed_checkpoint, strict=False)
        net.to(device)
        net.eval()

    # load samples
    samples = load_samples(cfg_inpaint["dataset"])
    # Get just one sample
    sample_batch, _ = next(iter(samples))
    sample = sample_batch.flatten(start_dim=1).to(device)

    # intitiate mask
    mask = create_checkerboard_mask(cfg_inpaint["image_size"], cfg_inpaint["num_blocks"], batch_size=1, device=device, channels=1)
    result = smc_inpaint(
        model=net,
        x=sample,
        mask=mask,
        num_steps=cfg_inpaint["num_steps"],
        num_particles=cfg_inpaint["num_particles"],
        sigma_1=cfg["training"]["sigma_1"],
        device_str=str(device),
        dtype_str="float32",
    )

    print("Sampling completed.")
    print(f"SMC inpainting energy (OOD score): {result.energy.item():.4f}")
    print(f"Hidden-region MSE at timestep 1: {result.reconstruction_loss.item():.4f}")
    if cfg_inpaint["plotting_samples"]:
        plot_inpainting_results(
            sample=sample,
            mask=mask,
            inpainted=result.sample,
            dimensions=cfg_inpaint["dimensions"],
            dataset_name=cfg_inpaint["dataset"],
            num_steps=cfg_inpaint["num_steps"],
            num_particles=cfg_inpaint["num_particles"],
            save_path="outputs",
        )
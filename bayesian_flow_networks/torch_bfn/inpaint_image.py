# inspired by https://github.com/instadeepai/protein-sequence-bfn/blob/main/inpaint.py

import torch as th
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple, Callable, Optional, Union
from torchtyping import TensorType as Tensor
import argparse
import os
from tqdm import tqdm
import numpy as np
import math
from torch_bfn.networks import UNetVDM
from torch_bfn.utils_train import load_config, build_model_from_config


def make_inpaint_fn(
        model: Callable[[Tensor], Tensor],
        num_steps: int = 100,
        num_particles: int = 1024,
        sample_dimension: int = 784,
) -> Tensor["B"]:
    """_summary_

    Args:
        params (_type_): _description_
        model (_type_): _description_
        num_steps (int, optional): _description_. Defaults to 100.
        num_particles (int, optional): _description_. Defaults to 1024.
        sample_dimension (int, optional): _description_. Defaults to 784.

    Returns:
        Callable[]: _description_
    """
    sigma_1 = 1e-3
    t_min = 1e-6
    eps = 1e-9
    x_min = -1.0
    x_max = 1.0

    def inpaint_fn(x: Tensor, mask: Tensor,) -> Tensor:
        """_summary_

        Args:
            x (Tensor): observed input (e.g. image), of shape (dim, e.g. flatten image)
            mask (Tensor): mask of the observed input, of same shape as x

        Returns:
            Tensor: inpainted sample from the model, of same shape as input
        """
        def cts_output_prediction(mu: Tensor, t: Tensor, gamma: float) -> Tensor:
            noise = model(mu, t)
            # maybe reshape here
            time_mask = (t < t_min)
            x_pred = (mu / (gamma + eps)) - th.sqrt((1. - gamma) / (gamma + eps)) * noise
            x_pred = th.where(time_mask, 0 * x_pred, x_pred)
            return x_pred.clip(min=x_min, max=x_max)

        def step_particle(mu: Tensor, gamma: float, alpha: float, t: Tensor) -> Tuple[Tensor, float]:
            """_summary_

            Args:
                y (Tensor): current state, in logit space, of shape
                sigma_1 (float): std of input at t=1
                t (Tensor): xx

            Returns:
                Tuple[Tensor, float]: new state, logit for SMC
            """
            x_pred = cts_output_prediction(mu, t, gamma)
            mse_loss = (x_pred - x).square()
            logits = (- mask * ((math.log(sigma_1) * mse_loss) / post_var)).mean()
            x_pred = th.where(mask, x, x_pred)
            y = x_pred + (1 / alpha) * th.randn_like(x_pred)
            return y, logits
        
        vectorized_step_particle = th.vmap(step_particle, in_dims=(0, 0))

        rho = 1.
        # uniform mu
        mu = th.zeros((num_particles, sample_dimension))

        for i in range(num_steps + 1):
            t = th.ones((sample_dimension, ), ) * (i / num_steps)
            post_var = th.pow(sigma_1, 2.0*t)
            gamma = 1 - post_var
            alpha = math.pow(sigma_1, (-2.0 * i / num_steps)) * (1 - math.pow(sigma_1, 2.0 / num_steps))
            y, logits = vectorized_step_particle(mu, gamma, alpha, t)
            mu = (rho * mu + alpha * y) / (rho + alpha)
            rho = rho + alpha
            # resample particles
            probs = F.softmax(logits)
            indices = Categorical(probs)
            indices_samples = indices.sample((num_particles, ))
            mu = mu[indices_samples]
        
        mu_1 = mu[0]
        t_1 = th.ones((sample_dimension, ))
        post_var = th.pow(sigma_1, 2.0*t_1)
        gamma = 1 - post_var
        output = cts_output_prediction(mu_1, t_1, gamma)
        #maybe some reshape here
        return output

    return inpaint_fn


if __name__ == "__main__":

    # Load model parameters
    model_path = "saved_models/best_model.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model path {model_path} does not exist")

    
    # initiate model
    cfg = load_config("configs/mnist_cts.yaml")
    net = build_model_from_config(cfg)
    checkpoint = th.load(model_path)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()

    # define dimension of sample, e.g. for a 28x28x1 image the sample dimension is 784
    sample_dimension = 784

    # preparing the inpainting function
    inpaint_fn = make_inpaint_fn(
        model=net,
        num_steps=20,
        num_particles=50,
        sample_dimension=sample_dimension,
    )
    
    # load inputs 
    sample_path = "samples"
    if not os.path.exists(sample_path):
        raise FileNotFoundError(f"Sample path {sample_path} does not exist")
    # Load all samples from directory
    samples = []
    for file in os.listdir(sample_path):
        if file.endswith(".png"):
            sample = th.load(os.path.join(sample_path, file))
            samples.append(sample)
    if not samples:
        raise ValueError("No .png files found in samples directory")
    
    # Create a checkerboard mask
    def create_checkerboard_mask(size):
        # Assuming square input, calculate side length
        side_length = int(math.sqrt(size))
        # Create indices grid
        row_indices = th.arange(side_length).reshape(1, -1)
        col_indices = th.arange(side_length).reshape(-1, 1)
        # Create checkerboard pattern
        mask = ((row_indices + col_indices) % 2).float()
        # Flatten to match input dimension
        return mask.reshape(-1)
    
    # Apply mask to each sample
    mask = create_checkerboard_mask(sample.shape[0])
    all_samples = []
    for sample in samples:
        inpainted = inpaint_fn(sample, mask)
        inpainted_sample = inpainted.reshape(-1)
        all_samples.append(inpainted_sample)
    samples = th.concatenate(all_samples, axis=0)
    
    print("Sampling completed.")
    print("Number of inpainted samples: ", len(samples))



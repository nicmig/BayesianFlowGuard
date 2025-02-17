# inspired by https://github.com/instadeepai/protein-sequence-bfn/blob/main/inpaint.py

import torch as th
import torch.nn.functional as F
from typing import Tuple, Callable, Optional, Union
from torchtyping import TensorType as Tensor
import argparse
import os
import time
from tqdm import tqdm
import numpy as np
#import models as well


def make_inpaint_fn(
        params: Tensor,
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
    K = 2
    beta_1 = 2.0

    def inpaint_fn(
        x: Tensor["B", "D", int],
        mask: Tensor["B"],
    ) -> Tensor["B", "D", "K"]:
        """_summary_

        Returns:
            Tensor: inpainted sample from the model, of shape (dim, K)
        """

        def step_particle(y: Tensor, z: Tensor, alpha: float, beta_s: float) -> Tuple[Tensor, float]:
            """_summary_

            Args:
                y (Tensor): _description_
                z (Tensor): _description_
                alpha (float): _description_
                beta_s (float): _description_

            Returns:
                Tuple[Tensor, float]: _description_
            """
            # predict using the model
            theta = F.softmax(y, axis=1)
            phi_logits = model(theta, t)
            phi = F.softmax(phi_logits, axis=-1)
            e_x = F.one_hot(x, num_classes=K, axis=-1)
            squarred_errors = np.sum((e_x - phi) **2, axis=-1)
            logit 




# Copyright (C) 2025 Niclas Flehmig <niclas.flehmig@ntnu.no>
# Copyright 2023 NNAISENSE SA
# Copyright (C) 2023 Maxime Robeyns <dev@maximerobeyns.com>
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
"""Main BFN methods"""

import torch as th
import torch.nn as nn
import torch.nn.functional as F
import math

from abc import abstractmethod
from typing import Tuple, Optional, Union
from torchtyping import TensorType as Tensor
from torch.distributions import Categorical, Normal, MixtureSameFamily

from torch_bfn.utils import str_to_torch_dtype, default, sandwich


class BFNetwork(nn.Module):
    """
    Abstract base class for neural networks (nn.Module) for use with
    torch_bfn.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def forward(
        self,
        x: Tensor["B", "D"],
        time: Tensor["B"]
    ) -> Tensor["B", "D"]:
        """Returns a value of the same shape as x (e.g. predicts the noise
        applied to x) at time t with optional conditioning information.

        Args:
            x: the current parameter vector
            time: current timestep

        Returns:
            Tensor["B", "D"]: updated parameter vector
        """
        raise NotImplementedError

class DiscreteBFNetwork(BFNetwork):
    """
    For discrete variants of BFNs, we require networks to use the last tensor
    dimemsion as the class label dimension, as is conventional in transformer
    models for language.
    """

    @abstractmethod
    def forward(
        self,
        x: Tensor["B", "D", "K"],
        time: Tensor["B"]
    ) -> Tensor["B", "D", "K"]:
        raise NotImplementedError


class ContinuousBFN(nn.Module):
    def __init__(
        self,
        dim: Union[Tuple[int], int],
        net: BFNetwork,
        *,
        device_str: str = "cpu",
        dtype_str: str = "float32",
        eps: float = 1e-8,
    ):
        """
        Bayesian flow network for continuous data.

        Args:
            dim: The dimensions of the data e.g. (8,) for 8-dimensional
                vectors, or (3, 64, 64) for RGB images with 64x64 pixels.
            net: The network to use; mapping [B, D] x [B] -> [B, D]
            device_str: PyTorch device to use
            dtype_str: PyTorch dtype to use
            eps: stability parameter
        """
        super().__init__()
        self.device = th.device(device_str)
        self.dtype = str_to_torch_dtype(dtype_str)
        self.dim = dim if isinstance(dim, Tuple) else (dim,)

        dtype_eps = th.finfo(self.dtype).eps
        self.eps = eps if eps < dtype_eps else dtype_eps
        self.net = net
        self.net = net.to(self.device, self.dtype)

    def cts_output_prediction(
        self,
        mu: Tensor["B", "D"],
        time: Tensor["B", 1],
        post_var: Tensor["B", 1],
        gamma: Tensor["B", 1],
        t_min=1e-10,
        x_min=-1.0,
        x_max=1.0,
        text_embed: Optional[Tensor["B", "E"]] = None,
    ) -> Tensor["B", "D"]:
        """Prediction of the network given mu, gamma and time; x_hat(theta, th)
        
        The network predicts noise (epsilon), and we convert it to x prediction using:
        x_pred = mu / gamma - sqrt((1-gamma)/gamma) * noise_pred
        
        Returns:
            Tensor["B", "D"]: Prediction for x
        """
        assert (time >= 0).all() and (time <= 1).all()
        
        # Pass time as (B, 1) - network handles embedding internally
        net_output = self.net(mu, time, text_embed) if text_embed is not None else self.net(mu, time)
        if net_output.ndim == 4:  # (B, C, H, W) -> some legacy networks
            net_output = sandwich(net_output)
        
        # Network predicts noise (epsilon)
        noise_pred = net_output.flatten(start_dim=1)
        
        # Convert noise prediction to x prediction
        scale = th.sqrt(post_var / gamma)
        x_pred = (mu / gamma) - (scale * noise_pred)
        x_pred = x_pred.clip(min=x_min, max=x_max)
        
        # For very small t, gamma -> 0 and the formula becomes numerically unstable, return zeros in that regime
        zeros = th.zeros_like(mu)
        return th.where(time < t_min, zeros, x_pred)

    def loss(
        self,
        x: Tensor["B", "D"],
        sigma_1: float = 1e-3,
        min_loss_var: float = -1,
        text_embed: Optional[Tensor["B", "E"]] = None,
    ) -> Tensor["B"]:
        """Continuous-time loss function; L∞(th)

        Args:
            x: training data
            min_var: variance at th=1 (sigma_1)
            min_loss_var: if > 0, clamps the post_variance denominator to soften
                the late-t penalty (optional knob from the official repo; -1 = off)
            text_embed: optional text embeddings for conditioning
        Returns:
            Tensor["B"]: loss
        """
        flat_target = x.flatten(start_dim=1)
        batch_size = x.size(0)
        
        # Sample t ~ Uniform(0, 1) for each sample in batch, shape (B, 1)
        time = th.rand(batch_size, 1, device=x.device, dtype=self.dtype)
        # Clamp to avoid numerical issues at t=0
        time = time.clamp(min=1e-6, max=1.0)
        
        # Compute posterior variance: gamma = 1 - sigma_1^(2t)
        post_variance = th.pow(sigma_1, 2*time)  # sigma_1^(2t)
        gamma = 1.0 - post_variance  # This is alpha_t in diffusion literature
        
        std= (gamma * (1. - gamma)).sqrt()
        
        # Create noisy input mu ~ N(gamma * x, gamma * (1-gamma))
        mu = (gamma * flat_target) + (std * th.randn_like(flat_target))
        
        # Get prediction from network
        x_pred = self.cts_output_prediction(mu=mu, time=time, post_var=post_variance, gamma=gamma, text_embed=text_embed)

        # mse loss / squared L2 norm
        mse = (x_pred - flat_target).square().mean(-1, keepdim=True)

        # Optional clamp to soften the late-t penalty
        if min_loss_var > 0:
            post_variance = post_variance.clamp(min=min_loss_var)

        # BFN continuous-time loss: L_infinity = - ln sigma_1 * ||(x - x_pred)||^2 / sigma_1^(2t)
        C = - math.log(sigma_1)
        loss = C * mse / post_variance

        return loss.mean()


    def discrete_loss(
        self,
        x: Tensor["B", "D"],
        sigma_1: float = 1e-3,
        n: int = 30,
    ) -> Tensor["B"]:
        """Discrete (n-step) loss function for continuous data.

        Args:
            x: training data
            cond: conditioning / class information
            sigma_1: standard deviatoin at th=1
            n: number of training steps

        Returns:
            Tensor["B"]: batch loss
        """
        # NEED TO BE TESTED
        flat_target = x.flatten(start_dim=1)
        batch_size = x.size(0)
        i = th.randint(low=1, high=n+1, size=batch_size, device=x.device, dtype=self.dtype)
        time = (i-1) / n
        # Clamp to avoid numerical issues at t=0
        time = time.clamp(min=1e-6, max=1.0)

        # Compute posterior variance: gamma = 1 - sigma_1^(2t)
        post_variance = th.pow(sigma_1, 2*time)  # sigma_1^(2t)
        gamma = 1.0 - post_variance 

        mean = gamma * flat_target
        std = (gamma * (1. - gamma)).sqrt()
        mu = mean + std * th.randn_like(mean)
        x_pred_mean = self.cts_output_prediction(mu=mu, time=time, gamma=gamma, post_var=post_variance)

        mse_loss = (x_pred_mean - flat_target).square().mean(-1, keepdim=True)
        alpha = n * (1 - th.pow(sigma_1, 2 / n)) / 2.0 * (th.pow(sigma_1, 2.0 * i / n))
        loss = alpha * mse_loss
        return loss.mean()

    @th.inference_mode()
    def sample(
        self,
        n_samples: int = 10,
        sigma_1: float = 1e-3,
        n_timesteps: int = 20,
        eta: float = 1e-5,
    ) -> Tensor["n_samples", "dim"]:
        """Standard sampling strategy as proposed in the original paper.

        Args:
            n_samples: number of samples to generate
            min_variance: variance at t=1 (sigma_1^2)
            n_timesteps: number of discrete sampling steps
        """
        batch = n_samples
        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        x0_pred = th.zeros((batch, *self.dim), **tkwargs).flatten(start_dim=1)
        rho = 1.0
        for i in range(1, n_timesteps):
            t = (i - 1) / n_timesteps
            # Pass time as (B, 1) for consistency
            times = th.ones((batch, 1), **tkwargs) * t
            times = times.clamp(min=0.001, max=1.0)
            post_variance = th.pow(sigma_1, 2.*times)
            gamma = 1 - post_variance
            
            noise_pred = self.net(x0_pred, times)
            noise_pred = sandwich(noise_pred)
            x_pred = (x0_pred.squeeze(-1) / gamma) - th.sqrt(post_variance / gamma) * noise_pred.squeeze(-1)
            x_pred = x_pred.clip(min=-1.0, max=1.0)

            alpha = math.pow(sigma_1, -2.*(i / n_timesteps)) * (1 - math.pow(sigma_1, 2.0 / n_timesteps))
            std = math.sqrt(1.0 / alpha)
            x_pred = x_pred + std * th.randn_like(x_pred)
            x0_pred = (rho * x0_pred + alpha * x_pred.squeeze(-1)) / (rho + alpha)
            rho = rho + alpha
        # Final step at t=1
        time_1 = th.ones((batch, 1), **tkwargs)
        post_variance_1 = math.pow(sigma_1, 2)
        gamma = 1. - post_variance_1
        noise_pred = self.net(x0_pred, time_1)
        noise_pred = sandwich(noise_pred)
        x_pred = (x0_pred / gamma) - math.sqrt(post_variance_1 / gamma) * noise_pred.squeeze(-1)
        x_pred = x_pred.clip(min=-1.0, max=1.0)
        return x_pred.reshape((batch, *self.dim))
    

    @th.inference_mode()
    def sde_sample(
        self,
        n_samples: int = 5,
        sigma_1: float = 1e-3,
        min_variance: float = 1e-6,
        eta: float = 1e-5,
        n_timesteps: int = 20,
    ) -> Tensor["n_samples", "dim"]:
        """Experimental SDE sampler inspired by https://github.com/ML-GSAI/BFN-Solver.

        This method is not used by the validated SMC OOD-detection pipeline.
        """
        batch = n_samples
        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        delta_t = ((1 - eta) / n_timesteps)
        # initialization distribution
        gamma = 1. - (min_variance**eta)
        std = (gamma * (1. - gamma))**0.5
        x0 = th.randn((batch, *self.dim), **tkwargs) * std # zero mean + noise * std, initial guess
        x0_pred = x0.flatten(start_dim=1)
        noise = th.randn_like(x0_pred, device=x0_pred.device)
        for i in range(n_timesteps):
            t = ((i / n_timesteps) * (1. - eta)) + eta
            post_variance = math.pow(sigma_1, 2.0*t)
            gamma_t = 1 - post_variance
            # Pass time as (B, 1) for consistency
            times = th.ones((batch, 1), **tkwargs) * t
            noise_pred = self.net(x0_pred, times)
            noise_pred = sandwich(noise_pred)
            alpha_t = 1 - post_variance
            sigma_t = math.sqrt(alpha_t * (1. - alpha_t))
            x_pred = (x0_pred - sigma_t * noise_pred.flatten(start_dim=1)) / alpha_t
            x_pred = x_pred.clip(min=-1.0, max=1.0)

            noise_pred = (x0_pred - x_pred * alpha_t) /sigma_t
            # sde
            f_t = 2 * math.log(sigma_1) * (1 - gamma_t) / (gamma_t)
            g_t = (-2 * math.log(sigma_1) * (1 - gamma_t))**0.5
            x0_pred = x0_pred - (f_t * x0_pred + g_t**2 * noise_pred / (gamma_t * post_variance)**0.5) * delta_t + (g_t * delta_t**0.5 * noise)
        t_1 = th.ones((batch, 1), **tkwargs)
        noise_pred_t = self.net(x0_pred, t_1)
        noise_pred_t = sandwich(noise_pred_t)
        post_variance_t = math.pow(sigma_1, 2.0)
        alpha_1 = 1 - post_variance_t
        sigma_t = math.sqrt(alpha_1 * (1. - alpha_1))
        x_pred_t = (x0_pred - sigma_t * noise_pred_t.flatten(start_dim=1)) / alpha_1
        x_pred_t = x_pred_t.clip(min=-1.0, max=1.0)
        return x_pred_t.reshape((batch, *self.dim))

    @th.inference_mode()
    def ode_sample(
        self,
        n_samples: int = 5,
        sigma_1: float = 1e-3,
        min_variance: float = 1e-6,
        eta: float = 1e-4,
        n_timesteps: int = 20
    ) -> Tensor["n_samples", "dim"]:
        """ODE sampler inspired by https://github.com/ML-GSAI/BFN-Solver."""
        batch = n_samples
        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        # initialization distribution
        gamma = 1 - (min_variance**eta)
        std = (gamma * (1 - gamma))**0.5
        x0 = th.randn((batch, *self.dim), **tkwargs) * std # zero mean + noise * std
        x0_pred = x0.flatten(start_dim=1)
        sigma_1 = th.tensor(sigma_1)
        for i in range(1, n_timesteps):
            t = (i - 1) / n_timesteps
            times = th.ones((batch, 1), **tkwargs) * t
            times = times.clamp(min=0.001, max=1.0)
            s = i / n_timesteps # s is the next time step
            post_variance = th.pow(sigma_1, 2*times)
            
            noise_pred = self.net(x0_pred, times) # (b, h*w, c)
            noise_pred = sandwich(noise_pred) # (b, h*w, c)
            alpha_t = 1 - post_variance
            sigma_t = th.sqrt(alpha_t * (1 - alpha_t))
            x_pred = (x0_pred - sigma_t * noise_pred.flatten(start_dim=1)) / alpha_t
            x_pred = x_pred.clip(min=-1.0, max=1.0) # clip x_pred
            noise_pred = (x0_pred - x_pred * alpha_t) / sigma_t
            # get schedule
            alpha_s = 1 - th.pow(sigma_1, 2*s)
            sigma_s = th.sqrt(alpha_s * (1 - alpha_s))
            lambda_t = th.log(alpha_t) - th.log(sigma_t)
            lambda_s = th.log(alpha_s) - th.log(sigma_s)
            h = lambda_s - lambda_t
            x0_pred = (sigma_s / sigma_t) * x0_pred - (alpha_s * (th.exp(-h) - 1.)) * x_pred # hallucination for the next step
        t_1 = th.ones((batch, 1), **tkwargs)
        noise_pred_t = self.net(x0_pred, t_1)
        noise_pred_t = sandwich(noise_pred_t)
        post_variance = th.pow(sigma_1, 2)
        alpha_1 = 1 - post_variance
        x_pred_t = (x0_pred - th.sqrt(alpha_1 * (1 - alpha_1)) * noise_pred_t.flatten(start_dim=1)) / alpha_1
        x_pred_t = x_pred_t.clip(min=-1.0, max=1.0)
        return x_pred_t.reshape((batch, *self.dim))

class DiscreteBFN(nn.Module):
    """
    A discrete Bayesian flow network, where every dimension of your problem
    must have the same number of class labels, K.
    """
    # TODO: must fix the discrete BFN
    def __init__(
        self,
        dim: Union[Tuple[int], int], # dimension of input
        K: int, # number of classes
        net: DiscreteBFNetwork,
        *,
        beta_1: float = 0.2, # beta of the accuracy schedule
        device_str: str = "cpu",
        dtype_str: str = "float32",
        eps: float = 1e-9,
    ):
        """Bayesian flow network for discrete data.

        Args:
            dim (Union[Tuple[int], int]): dimension of the input e.g. (8,) for 8-dimensional
                vectors, or (3, 64, 64) for RGB images with 64x64 pixels.
            beta_1 (float, optional): beta of the accuracy schedule; how much information is revealed at each step. Defaults to 0.2.
            dtype_str (str, optional): data type. Defaults to "float32".
            eps (float, optional): prevent division by zero. Defaults to 1e-9.
        """
        super().__init__()
        self.device = th.device(device_str) # move to device
        self.dtype = str_to_torch_dtype(dtype_str) # convert string into the desired torch dtype
        self.dim = dim if isinstance(dim, Tuple) else (dim,)
        self.K = K
        assert beta_1 > 0.0, "beta_1 must be positive"
        self.beta_1 = beta_1

        dtype_eps = th.finfo(self.dtype).eps
        self.eps = eps if eps < dtype_eps else dtype_eps

        self.net = net.to(self.device, self.dtype) # move BFN to device and set the right dtype

    def _pad_to_dim(self, a: Tensor["B"]) -> Tensor["B", "1*dim"]:
        return a.view(a.shape[0], *((1,) * len(self.dim)))

    def discrete_output_dist(
        self,
        theta: Tensor["B", "D", "K", bool], # parameter for each class
        time: Tensor["B"],
    ) -> Tensor["B", "D", "K"]:
        """Returns the logits of the output distribution."""
        assert (time >= 0).all() and (time <= 1).all()
       
        # Rescale theta from [0,1] to [-1,1] range
        theta = (2 * theta) - 1        
        phi_logits = self.net(theta, time)
        return phi_logits

    def loss(
        self,
        x: Tensor["B", "D", int],
        beta_1: Optional[float] = None,
    ) -> Tensor["B"]:
        """Continuous-time loss for discrete data"""
        beta_1 = default(beta_1, self.beta_1)
        assert beta_1 > 0.0
        assert (x >= 0).all() and (
            x < self.K
        ).all(), f"x must contain class labels between 0 and {self.K}"

        # an updated loss based on a new publication https://www.biorxiv.org/content/10.1101/2024.09.24.614734v1
        time = th.rand((x.size(0),), device=x.device, dtype=self.dtype).unsqueeze(-1)
        time = (th.ones_like(x).flatten(start_dim=1) * time).reshape_as(x)
        time = time.flatten(start_dim=1).float()
        flat_target = x.flatten(start_dim=1)
        beta_t = beta_1 * th.pow(time, 2.0)
        alpha_t = 2 * beta_1 * time
        e_x = F.one_hot(flat_target.long(), num_classes=self.K)
        mean = beta_t.unsqueeze(-1) * (self.K * e_x - 1)
        std = (beta_t * self.K).sqrt().unsqueeze(-1)
        y_samples = mean + std * th.randn_like(mean)
        theta = th.softmax(y_samples, -1)
        out_logits = self.discrete_output_dist(theta, time.unsqueeze(-1))
        out_probs = th.softmax(out_logits.squeeze(-1), axis=-1)
        mse_loss = (e_x - out_probs).square()
        loss = (alpha_t / 2) * mse_loss.sum(-1)
        return loss.mean()
  
    def discrete_loss(
        self,
        x: Tensor["B", "D", int],
        beta_1: Optional[float] = None,
        n: int = 30,
    ) -> Tensor["B"]:
        """Discrete-time loss for discrete data.
        Args:
            x: input data
            beta_1: initial beta value
            n: number of steps   

        Returns:
            Tensor: loss of one batch
        """
        beta_1 = default(beta_1, self.beta_1)
        assert beta_1 > 0.0
        assert (x >= 0).all() and (x < self.K).all(), f"x must contain class labels between 0 and {self.K}"
        # PROBS NEED SOME REFINEMENt
        i = th.randint(1, n + 1, (x.size(0),)).to(x.device)
        time = (i - 1) / n
        beta = beta_1 * time.pow(2.0)
        target = x.flatten(start_dim=1)
        e_x = F.one_hot(target.long(), num_classes=self.K).float()
        mean = beta.view(-1, 1, 1) * ((self.K * e_x) - 1)
        std = (beta * self.K).view(-1, 1, 1).sqrt()
        yp_samples = mean + std * th.randn_like(mean)
        theta = th.softmax(yp_samples, -1)
        out_logits = self.discrete_output_dist(theta, time) # probability of the output_params
        out_probs = th.softmax(out_logits, axis= -1)
        # we want a mixed distribution of the predicted noise from our network and our current guess for the distribution 
        alpha = beta_1 * ((2 * i - 1) / n**2)

        # getting the receiver distribution
        receiver_categorical = Categorical(probs=out_probs.unsqueeze(-2))
        classes = th.arange(self.K, device=self.device).long().unsqueeze(0).unsqueeze(0)
        e_x_receiver = F.one_hot(classes, num_classes=self.K).float()
        receiver_comp = Normal((alpha.view(-1, 1, 1, 1) * ((self.K * e_x_receiver) - 1)), (alpha.view(-1, 1, 1, 1) * self.K).sqrt())
        receiver_dist = MixtureSameFamily(receiver_categorical, receiver_comp)
        
        # getting the send distribution
        y_mean = alpha.view(-1, 1, 1) * (self.K * e_x - 1)
        y_std = (alpha * self.K).view(-1, 1, 1).sqrt()
        sender_dist = Normal(y_mean, y_std) # sender distribution

        y_samples = sender_dist.sample(th.Size())
        loss = n * (sender_dist.log_prob(y_samples) - receiver_dist.log_prob(y_samples)).sum(-1).mean(1, keepdims=True) # (batch_size, 1)
        return loss.mean()

    @th.inference_mode()
    def sample(
        self,
        n_samples: int = 10,
        beta_1: Optional[float] = None,
        n_timesteps: int = 20,
        sampling_strategy: str = "default",
    ) -> Union[Tensor["n_samples", "dim"], Tensor["n_samples", "Y", "dim"]]:

        batch = n_samples

        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        b1 = th.tensor((default(beta_1, self.beta_1),), **tkwargs)
        sample_length = th.prod(th.tensor(self.dim)) if isinstance(self.dim, tuple) else self.dim
        if sampling_strategy == "default":
            #NOTE: this haven'th been tested after some adjustment
            theta = th.full((batch, sample_length, self.K), 1 / self.K, **tkwargs)
            for i in range(1, n_timesteps + 1):
                time = th.ones((batch, *self.dim), **tkwargs) * (i / n_timesteps)
                flat_time = time.flatten(start_dim=1).unsqueeze(-1)
                out_logits = self.discrete_output_dist(theta, flat_time)
                out_probs = th.softmax(out_logits.squeeze(-1), axis=-1)
                out_dist = Categorical(probs=out_probs)
                k_samples = out_dist.sample((1,)).squeeze(0)
                alpha = b1 * ((2 * i - 1) / n_timesteps**2)
                e_k = F.one_hot(k_samples, num_classes=self.K).float()
                std = (alpha * self.K).sqrt()
                y = alpha * (self.K * e_k - 1) + std * th.randn_like(std)
                theta_prime = y.exp() * theta
                theta = th.softmax(theta_prime, -1)
            out_logits = self.discrete_output_dist(theta, th.tensor((1,), **tkwargs))
            out_probs = th.softmax(out_logits, axis= -1)
            out_sample = th.argmax(out_probs, axis=-1)
        elif sampling_strategy == "ODE":
            #NOTE: there is some bug
            z = th.randn((batch, *self.dim, self.K), **tkwargs)
            flat_z = z.flatten(start_dim=1, end_dim=3)
            y_0 = th.zeros((batch, *self.dim, self.K), **tkwargs)
            flat_y_0 = y_0.flatten(start_dim=1, end_dim=3)
            for i in range(n_timesteps):
                time = th.ones((batch, *self.dim), **tkwargs) * (i / n_timesteps)
                flat_time = time.flatten(start_dim=1).unsqueeze(-1)
                #s = th.ones((batch, *self.dim), **tkwargs) * (i + 1) / n_timesteps
                s = (i + 1) / n_timesteps
                #flat_s = s.flatten(start_dim=1)
                if i == 0:
                    theta = th.softmax(flat_y_0, axis=-1)
                else:
                    theta = th.softmax(y, axis=-1)
                out_logits = self.discrete_output_dist(theta, flat_time)
                out_probs = th.softmax(out_logits.squeeze(-1), axis=-1)
                beta_s = (beta_1 * math.pow(s, 2.0))
                y = beta_s * ((self.K * out_probs) -1) + math.sqrt(self.K * beta_s) * flat_z
            
            theta = th.softmax(y, axis=-1)
            out_logits = self.discrete_output_dist(theta, th.ones(*flat_time.shape ,**tkwargs))
            out_probs = th.softmax(out_logits.squeeze(-1), axis=-1)
            out_sample = th.argmax(out_probs, axis=-1)

        self.net.train()
        return out_sample.view(n_samples, *self.dim)
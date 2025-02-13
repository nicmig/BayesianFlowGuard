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

import torch as t
import torch.nn as nn
import torch.nn.functional as F
import math

from abc import abstractmethod
from typing import Tuple, Optional, Union
from torchtyping import TensorType as Tensor
from torch.distributions import Categorical, Normal, MixtureSameFamily

from torch_bfn.utils import str_to_torch_dtype, exists, default, sandwich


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
        eps: float = 1e-9,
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
        self.device = t.device(device_str)
        self.dtype = str_to_torch_dtype(dtype_str)
        self.dim = dim if isinstance(dim, Tuple) else (dim,)

        dtype_eps = t.finfo(self.dtype).eps
        self.eps = eps if eps < dtype_eps else dtype_eps
        self.net = net
        self.net = net.to(self.device, self.dtype)

    def cts_output_prediction(
        self,
        mu: Tensor["B", "D"],
        time: Tensor["B", "D"],
        gamma: Tensor["B", 1],
        t_min=1e-6,
        x_min=-1.0,
        x_max=1.0,
    ) -> Tensor["B", "D"]:
        assert (time >= 0).all() and (time <= 1).all()
        assert mu.dim() == time.dim()
        noise = self.net(mu, time)
        noise = sandwich(noise)
        mask = (time < t_min).unsqueeze(-1)
        x_pred_mean = (mu / (gamma + self.eps)).unsqueeze(-1) - t.sqrt((1.0 - gamma) / (gamma + self.eps)).unsqueeze(-1) * noise
        x_pred_mean = t.where(mask, 0 * x_pred_mean, x_pred_mean)
        return x_pred_mean.squeeze(-1).clip(min=x_min, max=x_max)

    def loss(
        self,
        x: Tensor["B", "D"],
        sigma_1: float = 1e-3,
    ) -> Tensor["B"]:
        """Continuous-time loss function; L∞(t)

        Args:
            x: training data
            sigma_1: standard deviation at t=1
        Returns:
            Tensor["B"]: loss
        """
        time = t.rand(x.size(0), device=x.device, dtype=self.dtype).unsqueeze(-1)
        time = (t.ones_like(x).flatten(start_dim=1) * time).reshape_as(x)
        time = time.flatten(start_dim=1).float()
        flat_target = x.flatten(start_dim=1)
        post_variance = t.pow(sigma_1, 2.0*time)
        gamma = 1.0 - post_variance
        std = (gamma * (1 - gamma) + self.eps).sqrt()
        mu = gamma * flat_target + std * t.randn_like(flat_target)
        x_pred = self.cts_output_prediction(mu, time, gamma)
        mse_loss = (x_pred - flat_target).square()
        loss = - (math.log(sigma_1) * mse_loss) / post_variance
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
            sigma_1: standard deviatoin at t=1
            n: number of training steps

        Returns:
            Tensor["B"]: batch loss
        """
        # NEED TO BE TESTED
        i = t.randint(0, n, x.size(0), device=x.device).unsqueeze(-1)
        time = i / n
        time = (t.ones_like(x).flatten(start_dim=1) * time).reshape_as(x)
        flat_target = x.flatten(start_dim=1)
        gamma = 1 - t.pow(sigma_1, 2.0*time)
        mean = gamma * flat_target
        std = ((gamma + self.eps) * (1 - (gamma + self.eps))).sqrt()
        mu = mean + std * t.randn_like(mean)
        x_pred_mean = self.cts_output_prediction(mu, time, gamma)
        mse_loss = (x_pred_mean - flat_target).square()
        alpha = n * (1 - t.pow(sigma_1, 2 / n)) / 2.0 * (t.pow(sigma_1, 2.0 * i / n))
        loss = alpha * mse_loss
        """s1 = t.tensor([sigma_1], device=x.device)
        i = t.randint(1, n + 1, (x.size(0),)).to(x.device)
        #i = self._pad_to_dim(i)
        time = (i - 1) / n
        gamma = 1 - s1.pow(2.0 * time)
        mean = gamma * x
        std = (gamma * (1 - gamma)).sqrt()
        mu = mean + std * t.randn_like(mean)
        x_pred = self.cts_output_prediction(mu, time, gamma)
        diff = (x - x_pred).pow(2.0).sum(-1).sqrt()
        loss = ((n * (s1.pow(2.0 / n))) / 2.0 * s1.pow((2.0 * i) / n)) * diff"""
        return loss.mean()

    @t.inference_mode()
    def sample(
        self,
        n_samples: int = 10,
        sigma_1: float = 0.001,
        n_timesteps: int = 20
    ) -> Union[Tensor["n_samples", "dim"], Tensor["n_samples", "Y", "dim"]]:
       
        batch = n_samples

        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        mu = t.zeros((batch, *self.dim), **tkwargs).flatten(start_dim=1)
        rho = 1.0
        for i in range(1, n_timesteps + 1):
            time = t.ones((batch, *self.dim), **tkwargs) * ((i - 1) / n_timesteps)
            time_flat = time.flatten(start_dim=1)
            post_variance = t.pow(sigma_1, 2.0*time_flat)
            gamma = 1 - post_variance
            x = self.cts_output_prediction(mu, time_flat, gamma)
            alpha = math.pow(sigma_1, (-2.0 * i / n_timesteps)) * (1 - math.pow(sigma_1, 2.0 / n_timesteps))
            std = math.sqrt((1 / (alpha + self.eps)))
            y = x + std * t.randn_like(x)
            mu = (rho * mu + alpha * y) / (rho + alpha)
            rho = rho + alpha
        time_1 = t.ones((batch, *self.dim), **tkwargs)
        time_1_flat = time_1.flatten(start_dim=1)
        post_variance = t.pow(sigma_1, 2.0*time_1_flat)
        gamma = 1 - post_variance
        outputs = self.cts_output_prediction(mu, time_1_flat, gamma)
        return outputs.reshape((batch, *self.dim))


class DiscreteBFN(nn.Module):
    """
    A discrete Bayesian flow network, where every dimension of your problem
    must have the same number of class labels, K.
    """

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
        self.device = t.device(device_str) # move to device
        self.dtype = str_to_torch_dtype(dtype_str) # convert string into the desired torch dtype
        self.dim = dim if isinstance(dim, Tuple) else (dim,)
        self.K = K
        assert beta_1 > 0.0, "beta_1 must be positive"
        self.beta_1 = beta_1

        dtype_eps = t.finfo(self.dtype).eps
        self.eps = eps if eps < dtype_eps else dtype_eps

        self.net = net.to(self.device, self.dtype) # move BFN to device and set the right dtype
        self.net.train()

        """Assert that the network has the right dimensions
        bs = 16 # batch size
        test_batch = t.randn(
            (bs, *self.dim, K), device=self.device, dtype=self.dtype
        )
        test_time = t.rand((bs,), device=self.device, dtype=self.dtype)
        # We use the presence of cond_dim as a way to identify conditional models
        if net.is_conditional_model:
            classes = t.randint(0, net.cond_dim, (bs, 1), device=self.device)
        else:
            classes = None
        
        out = self.net(test_batch, test_time, classes)
        assert out.shape == (bs, *self.dim, self.K)"""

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

        #phi_logits = self.net(theta, time.view(-1))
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

        # the action starts here
        # a new updated loss based on a new publication https://www.biorxiv.org/content/10.1101/2024.09.24.614734v1
        time = t.rand((x.size(0),), device=x.device, dtype=self.dtype)
        beta_t = beta_1 * time.pow(2.0)
        x = x.flatten(start_dim=1)
        alpha_t = 2 * beta_1 * time
        e_x = F.one_hot(x.long(), num_classes=self.K)
        mean = beta_t.view(-1, 1, 1) * (self.K * e_x - 1)
        std = (beta_t * self.K).view(-1, 1, 1).sqrt()
        y_samples = mean + std * t.randn_like(mean)
        theta = t.softmax(y_samples, -1)
        out_logits = self.discrete_output_dist(theta, time)
        out_probs = t.softmax(out_logits, axis=-1)
        diff = (e_x - out_probs).pow(2.0).sum(-1).sqrt()
        loss = ((alpha_t.unsqueeze(-1)/2) * diff).mean(1, keepdims=True) # (batch_size, 1)
        return loss.mean()
    # MAYBE ADD THE OLD CONTINUOUS LOSS JUST AS OPTION
    def discrete_loss(
        self,
        x: Tensor["B", "D", int],
        beta_1: Optional[float] = None,
        n: int = 30,
    ) -> Tensor["B"]:
        """Discrete-time loss for discrete data.
        Args:
            x: input data
            cond: conditioning / class information
            beta_1: initial beta value
            n: number of steps
            cond_scale: scale to apply to the conditional signal
            rescaled_phi: another lever to influence the conditioning signal       

        Returns:
            Tensor: loss of one batch
        """
        beta_1 = default(beta_1, self.beta_1)
        assert beta_1 > 0.0
        assert (x >= 0).all() and (x < self.K).all(), f"x must contain class labels between 0 and {self.K}"

        i = t.randint(1, n + 1, (x.size(0),)).to(x.device)
        time = (i - 1) / n
        beta = beta_1 * time.pow(2.0)
        target = x.flatten(start_dim=1)
        e_x = F.one_hot(target.long(), num_classes=self.K).float()
        mean = beta.view(-1, 1, 1) * ((self.K * e_x) - 1)
        std = (beta * self.K).view(-1, 1, 1).sqrt()
        yp_samples = mean + std * t.randn_like(mean)
        theta = t.softmax(yp_samples, -1)
        out_logits = self.discrete_output_dist(theta, time) # probability of the output_params
        out_probs = t.softmax(out_logits, axis= -1)
        # we want a mixed distribution of the predicted noise from our network and our current guess for the distribution 
        alpha = beta_1 * ((2 * i - 1) / n**2)

        # getting the receiver distribution
        receiver_categorical = Categorical(probs=out_probs.unsqueeze(-2))
        classes = t.arange(self.K, device=self.device).long().unsqueeze(0).unsqueeze(0)
        e_x_receiver = F.one_hot(classes, num_classes=self.K).float()
        receiver_comp = Normal((alpha.view(-1, 1, 1, 1) * ((self.K * e_x_receiver) - 1)), (alpha.view(-1, 1, 1, 1) * self.K).sqrt())
        receiver_dist = MixtureSameFamily(receiver_categorical, receiver_comp)
        
        # getting the send distribution
        y_mean = alpha.view(-1, 1, 1) * (self.K * e_x - 1)
        y_std = (alpha * self.K).view(-1, 1, 1).sqrt()
        sender_dist = Normal(y_mean, y_std) # sender distribution

        y_samples = sender_dist.sample(t.Size())
        loss = n * (sender_dist.log_prob(y_samples) - receiver_dist.log_prob(y_samples)).sum(-1).mean(1, keepdims=True) # (batch_size, 1)
        return loss.mean()

    @t.inference_mode()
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
        b1 = t.tensor((default(beta_1, self.beta_1),), **tkwargs)
        sample_length = t.prod(t.tensor(self.dim)) if isinstance(self.dim, tuple) else self.dim
        if sampling_strategy == "default":
            theta = t.full((batch, sample_length, self.K), 1 / self.K, **tkwargs)
            for i in range(1, n_timesteps + 1):
                time = t.tensor(((i - 1) / n_timesteps,), **tkwargs)
                time = self._pad_to_dim(time)
                out_logits = self.discrete_output_dist(theta, time)
                out_probs = t.softmax(out_logits, axis=-1)
                out_dist = Categorical(probs=out_probs)
                k_samples = out_dist.sample((1,)).squeeze(0)
                alpha = b1 * ((2 * i - 1) / n_timesteps**2)
                e_k = F.one_hot(k_samples, num_classes=self.K).float()
                std = (alpha * self.K).sqrt()
                y = alpha * (self.K * e_k - 1) + std * t.randn_like(std)
                theta_prime = y.exp() * theta
                theta = t.softmax(theta_prime, -1)
            out_logits = self.discrete_output_dist(theta, t.tensor((1,), **tkwargs))
            out_probs = t.softmax(out_logits, axis= -1)
            out_sample = t.argmax(out_probs, axis=-1)
        elif sampling_strategy == "ODE":
            z = t.randn((batch, sample_length, self.K), **tkwargs)
            y_0 = t.zeros((batch, sample_length, self.K), **tkwargs)
            for i in range(n_timesteps + 1):
                time = t.ones((batch, sample_length*self.K), **tkwargs) * (i / n_timesteps)
                #time = t.tensor((i / n_timesteps,), **tkwargs).unsqueeze(-1)
                #time = self._pad_to_dim(time)
                #s = t.tensor(((i + 1) / n_timesteps,), **tkwargs)
                s = t.ones((batch, sample_length*self.K), **tkwargs) * (i + 1) / n_timesteps
                if i == 0:
                    theta = t.softmax(y_0, axis=-1)
                else:
                    theta = t.softmax(y, axis=-1)
                out_logits = self.discrete_output_dist(theta, time)
                out_probs = t.softmax(out_logits, axis= -1)
                beta_s = beta_1 * s ** 2.0
                y = beta_s * (self.K * out_probs -1) + t.sqrt(self.K * beta_s) * z
            
            theta = t.softmax(y, axis=-1)
            out_logits = self.discrete_output_dist(theta, t.tensor((1,), **tkwargs))
            out_probs = t.softmax(out_logits, axis=-1)
            out_sample = t.argmax(out_probs, axis=-1)

        self.net.train()
        return out_sample.view(n_samples, *self.dim)
    

    """def greedy_inpaint(
            self,
            num_steps: int = 30,
            num_particles: int = 1024,
            dim: int = 784,
            beta_1: float= 2.0,

    ) -> Tensor[""]"""

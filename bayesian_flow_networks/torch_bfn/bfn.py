# Copyright (C) 2025 Niclas Flehmig <niclas.flehmig@ntnu.no>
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

from abc import abstractmethod
from typing import Tuple, Optional, Union
from torchtyping import TensorType as Tensor
from torch.distributions import Categorical, Normal, MixtureSameFamily

from torch_bfn.utils import str_to_torch_dtype, exists, default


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
        time: Tensor["B"],
        cond: Optional[Tensor["B", "C"]] = None,
        cond_drop_prob: Optional[float] = None,
    ) -> Tensor["B", "D"]:
        """Returns a value of the same shape as x (e.g. predicts the noise
        applied to x) at time t with optional conditioning information.

        Args:
            x: the current parameter vector
            time: current timestep
            cond: conditioning information
            cond_drop_prob: probability of dropping conditioning info out for
                classifier-free guidance.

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
        time: Tensor["B"],
        cond: Optional[Tensor["B", "C"]],
        cond_drop_prob: Optional[float] = None,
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

        self.net = net.to(self.device, self.dtype)
        self.net.train()

        # Assert that the network has the right dimensions
        bs = 16
        test_batch = t.randn(
            (bs, *self.dim), device=self.device, dtype=self.dtype
        )
        test_time = t.rand((bs,), device=self.device, dtype=self.dtype)
        # We use the presence of cond_dim as a way to identify conditional models
        if net.is_conditional_model:
            classes = t.randint(0, net.cond_dim, (bs, 1), device=self.device)
        else:
            classes = None
        out = self.net(test_batch, test_time, classes)
        assert out.shape == (bs, *self.dim)

    def _pad_to_dim(self, a: Tensor["B"]) -> Tensor["B", "1*dim"]:
        return a.view(a.shape[0], *((1,) * len(self.dim)))

    def cts_output_prediction(
        self,
        mu: Tensor["B", "D"],
        time: Tensor["B", 1],
        gamma: Tensor["B", 1],
        cond: Optional[Tensor["B", "C"]] = None,
        t_min=1e-10,
        x_min=-1.0,
        x_max=1.0,
    ) -> Tensor["B", "D"]:
        assert (time >= 0).all() and (time <= 1).all()
        assert mu.dim() == time.dim()
        zeros = t.zeros_like(mu)
        if cond is not None:
            eps = self.net(mu, time.view(-1), cond)
        else:
            eps = self.net(mu, time.view(-1))
        x = (mu / gamma) - t.sqrt((1.0 - gamma) / gamma) * eps
        x = t.clip(x, x_min, x_max)
        return t.where(time < t_min, zeros, x)

    def loss(
        self,
        x: Tensor["B", "D"],
        cond: Optional[Tensor["B", "C"]] = None,
        sigma_1: float = 0.002,
    ) -> Tensor["B"]:
        """Continuous-time loss function; L∞(t)

        Args:
            x: training data
            cond: an optional class / conditioning vector
            sigma_1: standard deviation at t=1

        Returns:
            Tensor["B"]: batch loss
        """
        s1 = t.tensor([sigma_1], device=x.device, dtype=self.dtype)
        time = t.rand((x.size(0),), device=x.device, dtype=self.dtype)
        time = self._pad_to_dim(time)
        gamma = 1.0 - s1.pow(2.0 * time)
        std = (gamma * (1 - gamma) + self.eps).sqrt()
        mean = gamma * x + std * t.randn_like(x)
        x_pred = self.cts_output_prediction(mean, time, gamma, cond)
        diff = (x - x_pred).flatten(1).pow(2.0).sum(-1).sqrt()
        loss = -(s1.log() * diff / s1.pow(2 * time.view(-1)))
        return loss

    def discrete_loss(
        self,
        x: Tensor["B", "D"],
        cond: Optional[Tensor["B", "C"]] = None,
        sigma_1: float = 0.002,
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
        s1 = t.tensor([sigma_1], device=x.device)
        i = t.randint(1, n + 1, (x.size(0),)).to(x.device)
        i = self._pad_to_dim(i)
        time = (i - 1) / n
        gamma = 1 - s1.pow(2.0 * time)
        mean = gamma * x
        std = (gamma * (1 - gamma)).sqrt()
        mu = mean + std * t.randn_like(mean)
        x_pred = self.cts_output_prediction(mu, time, gamma, cond)
        diff = (x - x_pred).pow(2.0).sum(-1).sqrt()
        loss = ((n * (s1.pow(2.0 / n))) / 2.0 * s1.pow((2.0 * i) / n)) * diff

        """gamma = 1.0 - s1.pow(2.0 * time)
        mask = gamma.view(-1) != 0
        mean = t.zeros_like(x)
        gnz = gamma[mask]  # gamma non-zero
        std = (gnz * (1 - gnz)).sqrt()
        mean[mask] = gnz * x[mask] + std * t.randn_like(x[mask])
        x_pred = t.zeros_like(mean)
        cts_output = self.cts_output_prediction(mean[mask], time[mask], gamma[mask], cond[mask])
        x_pred[mask] = cts_output
        loss = (n * (1.0 - s1.pow(2.0 / n))) / (2.0 * s1.pow(2.0 * i / n))
        diff = (x - x_pred).flatten(1).pow(2.0).sum(-1).sqrt()
        loss = loss * diff"""
        return loss

    @t.inference_mode()
    def sample(
        self,
        n_samples: int = 10,
        sigma_1: float = 0.001,
        n_timesteps: int = 20,
        cond: Optional[Tensor["Y", "cond_dim"]] = None,
        cond_scale: Optional[float] = None,  # 1.
        rescaled_phi: Optional[float] = None,  # 0.0,
    ) -> Union[Tensor["n_samples", "dim"], Tensor["n_samples", "Y", "dim"]]:
        if exists(cond):
            if cond.ndim == 1:
                cond = cond[:, None]
            n_cond = cond.size(0)
            cond = cond.repeat_interleave(n_samples, 0)
            batch = cond.size(0)
        else:
            batch = n_samples

        self.net.eval()
        tkwargs = {"device": self.device, "dtype": self.dtype}
        s1 = t.tensor((sigma_1,), **tkwargs)
        mu = t.zeros((batch, *self.dim), **tkwargs)
        rho = 1.0
        for i in range(1, n_timesteps + 1):
            time = t.tensor(((i - 1) / n_timesteps,), **tkwargs)
            time = self._pad_to_dim(time)
            gamma = 1 - s1.pow(2 * time)
            x = self.cts_output_prediction(
                mu, time, gamma, cond, cond_scale, rescaled_phi
            )
            alpha = s1.pow(-2 * i / n_timesteps) * (1 - s1.pow(2 / n_timesteps))
            std = (1 / alpha + self.eps).sqrt()
            y = x + std * t.randn_like(x)
            mu = (rho * mu + alpha * y) / (rho + alpha)
            rho = rho + alpha
        t1 = self._pad_to_dim(t.tensor((1,), **tkwargs))
        outputs = self.cts_output_prediction(
            mu, t1, 1 - s1.pow(2.0), cond, cond_scale, rescaled_phi
        )
        self.net.train()
        if cond is not None:
            outputs = outputs.view(n_cond, n_samples, *outputs.shape[1:])
        return outputs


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
        cond: Optional[Tensor["B", "C"]] = None,
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
    ) -> Tensor["B", "D", "K"]:
        """Returns the logits of the output distribution."""
        assert (time >= 0).all() and (time <= 1).all()
       
        # Rescale theta from [0,1] to [-1,1] range
        theta = (2 * theta) - 1        
        if cond is not None:
            if exists(cond_scale) or exists(rescaled_phi):
                phi_logits = self.net.forward_with_cond_scale(
                theta,
                time.view(-1),
                cond,
                cond_scale=default(cond_scale, 1.0),
                rescaled_phi=default(rescaled_phi, 0.0),
                )
            else:
                phi_logits = self.net(theta, time.view(-1), cond)
        else:
            phi_logits = self.net(theta, time.view(-1))
        return phi_logits

    def loss(
        self,
        x: Tensor["B", "D", int],
        beta_1: Optional[float] = None,
        cond: Optional[Tensor["B", "C"]] = None,
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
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
        out_logits = self.discrete_output_dist(theta, time, cond, cond_scale, rescaled_phi)
        out_probs = t.softmax(out_logits, axis=-1)
        diff = (e_x - out_probs).pow(2.0).sum(-1).sqrt()
        loss = ((alpha_t.unsqueeze(-1)/2) * diff).mean(1, keepdims=True) # (batch_size, 1)
        return loss.mean()
    # MAYBE ADD THE OLD CONTINUOUS LOSS JUST AS OPTION
    def discrete_loss(
        self,
        x: Tensor["B", "D", int],
        cond: Optional[Tensor["B", "C"]] = None,
        beta_1: Optional[float] = None,
        n: int = 30,
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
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
        out_logits = self.discrete_output_dist(theta, time, cond, cond_scale, rescaled_phi) # probability of the output_params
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
        cond: Optional[Tensor["Y", "C"]] = None,
        cond_scale: Optional[float] = None,
        rescaled_phi: Optional[float] = None,
        sampling_strategy: str = "default",
    ) -> Union[Tensor["n_samples", "dim"], Tensor["n_samples", "Y", "dim"]]:
        if exists(cond):
            if cond.ndim == 1:
                cond = cond[:, None]
            n_cond = cond.size(0)
            cond = cond.repeat_interleave(n_samples, 0)
            batch = cond.size(0)
        else:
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
                out_logits = self.discrete_output_dist(theta, time, cond, cond_scale, rescaled_phi)
                out_probs = t.softmax(out_logits, axis=-1)
                out_dist = Categorical(probs=out_probs)
                k_samples = out_dist.sample((1,)).squeeze(0)
                alpha = b1 * ((2 * i - 1) / n_timesteps**2)
                e_k = F.one_hot(k_samples, num_classes=self.K).float()
                std = (alpha * self.K).sqrt()
                y = alpha * (self.K * e_k - 1) + std * t.randn_like(std)
                theta_prime = y.exp() * theta
                theta = t.softmax(theta_prime, -1)
            out_logits = self.discrete_output_dist(theta, t.tensor((1,), **tkwargs), cond, cond_scale, rescaled_phi)
            out_probs = t.softmax(out_logits, axis= -1)
            out_sample = t.argmax(out_probs, axis=-1)
        elif sampling_strategy == "ODE":
            z = t.randn((batch, sample_length, self.K), **tkwargs)
            y_0 = t.zeros((batch, sample_length, self.K), **tkwargs)
            for i in range(n_timesteps + 1):
                time = t.tensor((i / n_timesteps,), **tkwargs)
                time = self._pad_to_dim(time)
                s = t.tensor(((i + 1) / n_timesteps,), **tkwargs)
                if i == 0:
                    theta = t.softmax(y_0, axis=-1)
                else:
                    theta = t.softmax(y, axis=-1)
                out_logits = self.discrete_output_dist(theta, time, cond, cond_scale, rescaled_phi)
                out_probs = t.softmax(out_logits, axis= -1)
                beta_s = beta_1 * s ** 2.0
                y = beta_s * (self.K * out_probs -1) + t.sqrt(self.K * beta_s) * z
            
            theta = t.softmax(y, axis=-1)
            out_logits = self.discrete_output_dist(theta, t.tensor((1,), **tkwargs), cond, cond_scale, rescaled_phi)
            out_probs = t.softmax(out_logits, axis=-1)
            out_sample = t.argmax(out_probs, axis=-1)

        self.net.train()
        if exists(cond):
            out_sample = out_sample.view(n_cond, n_samples, *self.dim)
        return out_sample.view(n_samples, *self.dim)
    

    """def greedy_inpaint(
            self,
            num_steps: int = 30,
            num_particles: int = 1024,
            dim: int = 784,
            beta_1: float= 2.0,

    ) -> Tensor[""]"""

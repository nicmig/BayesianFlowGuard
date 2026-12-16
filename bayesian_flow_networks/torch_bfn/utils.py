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
"""Utility functions"""
from __future__ import annotations

import copy
import numpy as np
import torch as t
import torch.nn as nn

from typing import Dict, TypeVar, Optional, Union, Callable
from torchtyping import TensorType as Tensor

T = TypeVar("T")


def default(val: Optional[T], d: Union[T, Callable[[], T]]) -> T:
    if val is not None:
        return val
    return d() if callable(d) else d

def sandwich(x: Tensor):
    return x.reshape(x.size(0), -1, x.size(-1))


def idx_to_float(idx: np.ndarray, num_bins: int):
    flt_zero_one = (idx + 0.5) / num_bins
    return (2.0 * flt_zero_one) - 1.0


def float_to_idx(flt: np.ndarray, num_bins: int):
    flt_zero_one = (flt / 2.0) + 0.5
    return t.clamp(t.floor(flt_zero_one * num_bins), min=0, max=num_bins - 1).long()


def quantize(flt, num_bins: int):
    return idx_to_float(float_to_idx(flt, num_bins), num_bins)


def copy_mod(mod: nn.Module) -> nn.Module:
    new_mod = copy.copy(mod)
    new_mod._parameters = copy.copy(mod._parameters)
    new_mod._buffers = copy.copy(mod._buffers)
    new_mod._modules = {
        name: copy_mod(child) for (name, child) in mod._modules.items()
    }
    return new_mod


class EMA(object):
    """
    Maintains an exponential moving average of the registered module's
    parameters.
    """

    def __init__(self, mu: float = 0.999):
        self.mu = mu
        self.shadow: Dict[str, t.Tensor] = {}

    def register(self, module: nn.Module):
        for name, param in module.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module: nn.Module):
        with t.no_grad():
            for name, param in module.named_parameters():
                if param.requires_grad:
                    self.shadow[name].data = (1.0 - self.mu) * param.data + self.mu * self.shadow[name].data

    def ema(self, module: nn.Module):
        with t.no_grad():
            for name, param in module.named_parameters():
                if param.requires_grad:
                    param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module: nn.Module) -> nn.Module:
        module_copy = copy_mod(module)
        # module_copy = type(module)(module.config).to(module.config.device)
        # module_copy.load_state_dict(module.state_dict())
        self.ema(module_copy)
        return module_copy

    def state_dict(self) -> Dict[str, t.Tensor]:
        return self.shadow

    def load_state_dict(self, state_dict: Dict[str, t.Tensor]):
        self.shadow = state_dict


def str_to_torch_dtype(name: str) -> t.dtype:
    dt = t.__dict__[name]
    assert isinstance(dt, t.dtype)
    return dt

def pe_encode(sequence_length: int, embedding_size: int) -> Tensor:
    """Positional encoding as described in original attention is all you need paper"""

    pe = t.zeros((sequence_length, embedding_size))
    pos = t.arange(sequence_length).unsqueeze(1)
    pe[:, 0::2] = t.sin(
        pos / t.pow(1000, t.arange(0, embedding_size, 2, dtype=t.float32) / embedding_size)
    )
    pe[:, 1::2] = t.cos(
        pos / t.pow(1000, t.arange(1, embedding_size, 2, dtype=t.float32) / embedding_size)
    )

    return pe


def pe_encode_float(x: Tensor, max_freq: float, embedding_size: int) -> Tensor:
    pe = t.zeros(list(x.shape) + [embedding_size], device=x.device)
    pos = (((x + 1) / 2) * max_freq).unsqueeze(-1)
    pe[..., 0::2] = t.sin(
        pos
        / t.pow(10000, t.arange(0, embedding_size, 2, dtype=t.float32, device=x.device) / embedding_size)
    )
    pe[..., 1::2] = t.cos(
        pos
        / t.pow(10000, t.arange(1, embedding_size, 2, dtype=t.float32, device=x.device) / embedding_size)
    )
    return pe
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch as th
from torch.utils.data import Dataset

from torch_bfn.modality.base import ModalityTransform


def _as_channel_windows(x) -> th.Tensor:
    windows = th.as_tensor(x, dtype=th.float32)
    if windows.ndim == 1:
        windows = windows.unsqueeze(0)
    if windows.ndim == 2:
        windows = windows.unsqueeze(1)
    if windows.ndim != 3:
        raise ValueError("Expected time-series input with shape (B, T) or (B, C, T).")
    if windows.shape[0] == 0 or windows.shape[1] == 0 or windows.shape[2] < 2:
        raise ValueError("Time-series input must contain samples, channels, and at least two time points.")
    if not th.isfinite(windows).all():
        raise ValueError("Time-series input contains NaN or infinite values.")
    return windows


class GramianAngularField(ModalityTransform):
    """Transforms fixed-length windows into Gramian Angular Summation Fields.

    Per-channel scaling is fitted on ID training data and reused for every later
    transform. Values outside the training range are clipped to [-1, 1].
    """

    def __init__(self, window_size: Optional[int] = None, method: str = "gasf"):
        if method != "gasf":
            raise ValueError("Only the GASF method is currently supported.")
        if window_size is not None and window_size < 2:
            raise ValueError("window_size must be at least 2.")
        self.window_size = window_size
        self.method = method
        self.center = None
        self.scale = None
        self.last_clipping_rate = None

    @property
    def is_fitted(self) -> bool:
        return self.center is not None and self.scale is not None

    @property
    def output_shape(self) -> Tuple[int, int, int]:
        if not self.is_fitted:
            raise RuntimeError("Fit the GAF transform before requesting output_shape.")
        return int(self.center.numel()), int(self.window_size), int(self.window_size)

    def fit(self, x) -> "GramianAngularField":
        windows = _as_channel_windows(x).cpu()
        if self.window_size is not None and windows.shape[-1] != self.window_size:
            raise ValueError(f"Expected window length {self.window_size}, got {windows.shape[-1]}.")
        self.window_size = int(windows.shape[-1])
        channel_min = windows.amin(dim=(0, 2))
        channel_max = windows.amax(dim=(0, 2))
        self.center = (channel_min + channel_max) / 2
        scale = (channel_max - channel_min) / 2
        self.scale = th.where(scale > 0, scale, th.ones_like(scale))
        self.last_clipping_rate = None
        return self

    def transform(self, x) -> th.Tensor:
        if not self.is_fitted:
            raise RuntimeError("Fit the GAF transform on ID training data first.")
        windows = _as_channel_windows(x)
        if windows.shape[1:] != (self.center.numel(), self.window_size):
            raise ValueError(
                f"Expected (C, T)=({self.center.numel()}, {self.window_size}), "
                f"got {tuple(windows.shape[1:])}."
            )
        center = self.center.to(windows.device).view(1, -1, 1)
        scale = self.scale.to(windows.device).view(1, -1, 1)
        scaled = (windows - center) / scale
        self.last_clipping_rate = (scaled.abs() > 1).float().mean(dim=(0, 2)).detach().cpu()
        phi = scaled.clamp(-1, 1).acos()
        return th.cos(phi.unsqueeze(-1) + phi.unsqueeze(-2))

    def state_dict(self) -> Dict:
        if not self.is_fitted:
            raise RuntimeError("Fit the GAF transform before saving it.")
        return {
            "type": "GramianAngularField",
            "method": self.method,
            "window_size": self.window_size,
            "center": self.center,
            "scale": self.scale,
        }

    def load_state_dict(self, state: Dict) -> "GramianAngularField":
        if state.get("type") != "GramianAngularField":
            raise ValueError("The supplied state is not a GramianAngularField state.")
        self.method = state["method"]
        self.window_size = int(state["window_size"])
        self.center = th.as_tensor(state["center"], dtype=th.float32).cpu()
        self.scale = th.as_tensor(state["scale"], dtype=th.float32).cpu()
        self.last_clipping_rate = None
        return self

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        th.save(self.state_dict(), path)

    @classmethod
    def load(cls, path) -> "GramianAngularField":
        state = th.load(path, weights_only=True, map_location="cpu")
        return cls().load_state_dict(state)


class WindowedTimeSeriesDataset(Dataset):
    """Fixed-stride windows from one time-major series, shaped (T,) or (T, C)."""

    def __init__(
        self,
        series,
        window_size: int,
        stride: int = 1,
        transform: Optional[ModalityTransform] = None,
        label: int = 0,
    ):
        values = th.as_tensor(series, dtype=th.float32)
        if values.ndim == 1:
            values = values.unsqueeze(-1)
        if values.ndim != 2:
            raise ValueError("Expected a time-major series with shape (T,) or (T, C).")
        if not th.isfinite(values).all():
            raise ValueError("The series contains NaN or infinite values.")
        if window_size < 2 or stride < 1:
            raise ValueError("window_size must be at least 2 and stride at least 1.")
        if values.shape[0] < window_size:
            raise ValueError("The series is shorter than one window.")
        self.series = values
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.transform = transform
        self.label = int(label)
        self.starts = list(range(0, values.shape[0] - window_size + 1, stride))

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int):
        start = self.starts[index]
        window = self.series[start:start + self.window_size].T
        if self.transform is not None:
            window = self.transform.transform(window.unsqueeze(0)).squeeze(0)
        return window, self.label

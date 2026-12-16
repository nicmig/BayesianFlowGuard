from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch as th
from torch.utils.data import DataLoader

from torch_bfn.modality import ModalityTransform
from torch_bfn.speed_inpainting import create_checkerboard_mask, smc_inpaint


class SMCInpaintingDetector:
    """Calibrates SMC inpainting energy using only in-distribution data."""

    def __init__(
        self,
        model,
        transform: Optional[ModalityTransform] = None,
        num_steps: int = 100,
        num_particles: int = 200,
        sigma_1: float = 1e-3,
        num_blocks: int = 4,
        batch_size: int = 4,
        quantile: float = 0.95,
        device_str: Optional[str] = None,
        dtype_str: str = "float32",
        dimensions: Optional[Tuple[int, ...]] = None,
    ):
        if not 0 < quantile < 1:
            raise ValueError("quantile must be between 0 and 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if device_str is None:
            try:
                device_str = str(next(model.parameters()).device)
            except StopIteration:
                device_str = "cpu"
        self.model = model.eval()
        self.transform = transform
        self.num_steps = int(num_steps)
        self.num_particles = int(num_particles)
        self.sigma_1 = float(sigma_1)
        self.num_blocks = int(num_blocks)
        self.batch_size = int(batch_size)
        self.quantile = float(quantile)
        self.device_str = device_str
        self.dtype_str = dtype_str
        self.dimensions = dimensions
        self.threshold = None
        self.calibration_mean = None
        self.calibration_std = None

    @property
    def is_calibrated(self) -> bool:
        return self.threshold is not None

    def _batches(self, data):
        if isinstance(data, DataLoader):
            for batch in data:
                yield batch[0]
            return
        values = th.as_tensor(data, dtype=th.float32)
        if values.ndim == 1:
            values = values.unsqueeze(0)
        for start in range(0, values.shape[0], self.batch_size):
            yield values[start:start + self.batch_size]

    def _dimensions(self, x) -> Tuple[int, ...]:
        if self.transform is not None:
            return self.transform.output_shape
        if self.dimensions is not None:
            return tuple(self.dimensions)
        if x.ndim < 3:
            raise ValueError("Provide dimensions when scoring flattened inputs.")
        return tuple(x.shape[1:])

    def score(self, data, return_diagnostics: bool = False) -> Union[np.ndarray, Dict[str, np.ndarray]]:
        """Scores batches or a DataLoader; higher energy means more OOD."""
        diagnostics = {
            "energy": [],
            "energy_path": [],
            "log_evidence": [],
            "reconstruction_loss": [],
            "min_ess": [],
            "mean_ess": [],
        }
        for batch in self._batches(data):
            x = self.transform.transform(batch) if self.transform is not None else batch
            dimensions = self._dimensions(x)
            batch_size = x.shape[0]
            mask = create_checkerboard_mask(
                dimensions,
                self.num_blocks,
                batch_size=batch_size,
                device=th.device(self.device_str),
            )
            result = smc_inpaint(
                self.model,
                x,
                mask,
                num_steps=self.num_steps,
                num_particles=self.num_particles,
                sigma_1=self.sigma_1,
                device_str=self.device_str,
                dtype_str=self.dtype_str,
            )
            diagnostics["energy"].append(result.energy.cpu().numpy())
            diagnostics["energy_path"].append((-result.step_log_weights).T.cpu().numpy())
            diagnostics["log_evidence"].append(result.log_evidence.cpu().numpy())
            diagnostics["reconstruction_loss"].append(result.reconstruction_loss.cpu().numpy())
            diagnostics["min_ess"].append(result.ess.min(dim=0).values.cpu().numpy())
            diagnostics["mean_ess"].append(result.ess.mean(dim=0).cpu().numpy())
        if not diagnostics["energy"]:
            raise ValueError("No samples were supplied for scoring.")
        diagnostics = {key: np.concatenate(value) for key, value in diagnostics.items()}
        return diagnostics if return_diagnostics else diagnostics["energy"]

    def calibrate(self, id_validation_data) -> float:
        """Sets the OOD threshold from held-out ID validation scores."""
        scores = self.score(id_validation_data)
        self.threshold = float(np.quantile(scores, self.quantile))
        self.calibration_mean = float(scores.mean())
        self.calibration_std = float(scores.std())
        return self.threshold

    def predict(self, data) -> np.ndarray:
        """Returns True for samples above the calibrated ID threshold."""
        if not self.is_calibrated:
            raise RuntimeError("Calibrate the detector on ID validation data before prediction.")
        return self.score(data) > self.threshold

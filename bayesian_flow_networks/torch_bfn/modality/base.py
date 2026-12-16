from abc import ABC, abstractmethod
from typing import Dict, Tuple

import torch as th


class ModalityTransform(ABC):
    """Converts raw modality batches into tensors accepted by a BFN."""

    @property
    @abstractmethod
    def output_shape(self) -> Tuple[int, ...]:
        pass

    @abstractmethod
    def fit(self, x) -> "ModalityTransform":
        pass

    @abstractmethod
    def transform(self, x) -> th.Tensor:
        pass

    @abstractmethod
    def state_dict(self) -> Dict:
        pass

    @abstractmethod
    def load_state_dict(self, state: Dict) -> "ModalityTransform":
        pass

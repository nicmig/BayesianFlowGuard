from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch as th
from torch.utils.data import DataLoader, Dataset, TensorDataset

from torch_bfn.modality import GramianAngularField, WindowedTimeSeriesDataset


def load_time_series(path) -> th.Tensor:
    """Loads a time-major (T,) or (T, C) series from NPY, NPZ, or CSV."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        key = "data" if "data" in archive else "arr_0"
        values = archive[key]
    elif suffix == ".csv":
        values = pd.read_csv(path).to_numpy()
    else:
        raise ValueError(f"Unsupported time-series file type: {suffix}")
    return th.as_tensor(values, dtype=th.float32)


def synthetic_windows(
    num_samples: int,
    window_size: int,
    channels: int,
    rng: np.random.Generator,
    noise_std: float,
) -> th.Tensor:
    time = th.linspace(0, 1, window_size)
    frequency = th.tensor(rng.uniform(0.8, 1.2, size=(num_samples, channels, 1)), dtype=th.float32)
    phase = th.tensor(rng.uniform(0, 2 * np.pi, size=(num_samples, channels, 1)), dtype=th.float32)
    signal = th.sin(2 * np.pi * frequency * time + phase)
    noise = th.tensor(rng.normal(0, noise_std, size=signal.shape), dtype=th.float32)
    return signal + noise


def _window_dataset(series, window_size: int, stride: int, transform=None) -> Dataset:
    return WindowedTimeSeriesDataset(series, window_size, stride=stride, transform=transform)


def _file_time_series_data(data_cfg: Dict):
    train_series = load_time_series(data_cfg["train_path"])
    validation_series = load_time_series(data_cfg["validation_path"])
    if "calibration_path" in data_cfg:
        calibration_series = load_time_series(data_cfg["calibration_path"])
    else:
        fraction = data_cfg.get("calibration_fraction", 0.2)
        if not 0 < fraction < 1:
            raise ValueError("calibration_fraction must be between 0 and 1.")
        split = int(train_series.shape[0] * (1 - fraction))
        window_size = data_cfg["window_size"]
        if split < window_size or train_series.shape[0] - split < window_size:
            raise ValueError("Both train and calibration splits must contain at least one window.")
        train_series, calibration_series = train_series[:split], train_series[split:]
    return train_series, validation_series, calibration_series


def get_time_series_loaders(data_cfg: Dict, training_cfg: Dict):
    """Builds ID train/validation/calibration loaders and a fitted GAF transform."""
    modality = data_cfg.get("transform", "gaf")
    if modality != "gaf":
        raise ValueError(f"Unsupported time-series transform: {modality}")
    window_size = int(data_cfg["window_size"])
    stride = int(data_cfg.get("stride", window_size))
    source = data_cfg.get("source", "file")

    if source == "synthetic":
        channels = int(data_cfg.get("channels", 1))
        seed = int(data_cfg.get("seed", 0))
        noise_std = float(data_cfg.get("noise_std", 0.05))
        rng = np.random.default_rng(seed)
        train = synthetic_windows(int(data_cfg.get("num_train", 128)), window_size, channels, rng, noise_std)
        validation = synthetic_windows(int(data_cfg.get("num_validation", 32)), window_size, channels, rng, noise_std)
        calibration = synthetic_windows(int(data_cfg.get("num_calibration", 32)), window_size, channels, rng, noise_std)
        transform = GramianAngularField(window_size=window_size).fit(train)
        train_dataset = TensorDataset(transform.transform(train), th.zeros(len(train)))
        validation_dataset = TensorDataset(transform.transform(validation), th.zeros(len(validation)))
        calibration_dataset = TensorDataset(transform.transform(calibration), th.zeros(len(calibration)))
    elif source == "file":
        train, validation, calibration = _file_time_series_data(data_cfg)
        raw_train = _window_dataset(train, window_size, stride)
        fit_windows = th.stack([raw_train[index][0] for index in range(len(raw_train))])
        transform = GramianAngularField(window_size=window_size).fit(fit_windows)
        train_dataset = _window_dataset(train, window_size, stride, transform)
        validation_dataset = _window_dataset(validation, window_size, stride, transform)
        calibration_dataset = _window_dataset(calibration, window_size, stride, transform)
    else:
        raise ValueError(f"Unknown time-series source: {source}")

    workers = int(training_cfg.get("num_workers", 0))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg["batch_size"]),
        shuffle=True,
        num_workers=workers,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=workers,
    )
    calibration_loader = DataLoader(
        calibration_dataset,
        batch_size=int(training_cfg["eval_batch_size"]),
        shuffle=False,
        num_workers=workers,
    )
    return train_loader, validation_loader, calibration_loader, transform

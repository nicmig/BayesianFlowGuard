"""Prepare healthy Paderborn recordings for multichannel GAF training.

Run from the repository root after extracting K001-K006:

    venv/bin/python bayesian_flow_networks/examples/preprocess_bearing_data.py
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as th
from scipy.io import loadmat
from scipy import signal

from torch_bfn.modality import GramianAngularField


SOURCE_RATE = 64000
TARGET_RATE = 2000
WINDOW_SIZE = 128
CHANNELS = ("phase_current_1", "phase_current_2", "vibration_1")
CONDITIONS = ("N09_M07_F10", "N15_M01_F10", "N15_M07_F04", "N15_M07_F10")
VIBRATION_BAND = (1000, 16000)


def read_channels(path: Path) -> dict:
    contents = loadmat(path)
    recording = next(value for key, value in contents.items() if not key.startswith("__"))
    y = recording["Y"][0, 0]
    available = {
        str(y["Name"][0, index].item()): y["Data"][0, index].ravel()
        for index in range(y["Name"].shape[1])
    }
    missing = set(CHANNELS) - set(available)
    if missing:
        raise ValueError(f"{path} is missing channels: {sorted(missing)}")
    result = {name: np.asarray(available[name], dtype=np.float64) for name in CHANNELS}
    if not all(np.isfinite(values).all() for values in result.values()):
        raise ValueError(f"{path} contains non-finite channel values")
    return result


def resample(values: np.ndarray) -> np.ndarray:
    return signal.resample_poly(values, TARGET_RATE, SOURCE_RATE)[:8000]


def vibration_envelope(values: np.ndarray) -> np.ndarray:
    sos = signal.butter(
        4,
        VIBRATION_BAND,
        btype="bandpass",
        fs=SOURCE_RATE,
        output="sos",
    )
    filtered = signal.sosfiltfilt(sos, values)
    return np.abs(signal.hilbert(filtered))


def process_recording(path: Path) -> np.ndarray:
    channels = read_channels(path)
    vibration = vibration_envelope(channels["vibration_1"])
    processed = [
        resample(channels["phase_current_1"]),
        resample(channels["phase_current_2"]),
        resample(vibration),
    ]
    if any(values.size < 8000 for values in processed):
        raise ValueError(f"{path} is shorter than four seconds")
    recording = np.stack([values[:8000] for values in processed], axis=1)
    usable = recording.shape[0] // WINDOW_SIZE * WINDOW_SIZE
    return recording[:usable].astype(np.float32)


def recording_path(input_dir: Path, bearing: str, condition: str, index: int) -> Path:
    return input_dir / bearing / f"{condition}_{bearing}_{index}.mat"


def all_recordings(input_dir: Path, bearings) -> list:
    return [
        recording_path(input_dir, bearing, condition, index)
        for bearing in bearings
        for condition in CONDITIONS
        for index in range(1, 21)
    ]


def held_out_recordings(input_dir: Path, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    calibration, test = [], []
    for condition in CONDITIONS:
        indices = rng.permutation(np.arange(1, 21))
        calibration.extend(recording_path(input_dir, "K006", condition, index) for index in indices[:10])
        test.extend(recording_path(input_dir, "K006", condition, index) for index in indices[10:])
    return calibration, test


def build_split(paths, output_path: Path) -> np.ndarray:
    recordings = []
    for index, path in enumerate(paths, start=1):
        if not path.exists():
            raise FileNotFoundError(path)
        recordings.append(process_recording(path))
        if index % 40 == 0:
            print(f"  Processed {index}/{len(paths)} recordings", flush=True)
    result = np.concatenate(recordings)
    np.save(output_path, result)
    print(f"Saved {output_path}: {result.shape}, {result.shape[0] // WINDOW_SIZE} windows")
    return result


def save_gaf_preview(train: np.ndarray, output_dir: Path) -> None:
    windows = th.from_numpy(train).reshape(-1, WINDOW_SIZE, len(CHANNELS)).permute(0, 2, 1)
    transform = GramianAngularField(window_size=WINDOW_SIZE).fit(windows)
    transform.save(output_dir / "gaf_transform.pt")
    first_window = windows[0:1]
    images = transform.transform(first_window)[0].numpy()

    figure, axes = plt.subplots(2, 3, figsize=(12, 7))
    milliseconds = np.arange(WINDOW_SIZE) / TARGET_RATE * 1000
    for channel, name in enumerate(CHANNELS):
        axes[0, channel].plot(milliseconds, first_window[0, channel].numpy(), linewidth=1)
        axes[0, channel].set_title(name)
        axes[0, channel].set_xlabel("Time within window (ms)")
        axes[0, channel].grid(alpha=0.2)
        image = axes[1, channel].imshow(images[channel], cmap="coolwarm", vmin=-1, vmax=1)
        axes[1, channel].set_title(f"GASF: {name}")
        figure.colorbar(image, ax=axes[1, channel], fraction=0.046)
    figure.tight_layout()
    figure.savefig(output_dir / "gaf_preview.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/bearing_data/extracted"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/bearing_data/processed_2k_128"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "id_train": all_recordings(args.input_dir, ("K001", "K002", "K003", "K004")),
        "id_validation": all_recordings(args.input_dir, ("K005",)),
    }
    splits["id_calibration"], splits["id_test"] = held_out_recordings(args.input_dir, args.seed)

    metadata = {
        "source_rate_hz": SOURCE_RATE,
        "target_rate_hz": TARGET_RATE,
        "window_size": WINDOW_SIZE,
        "window_duration_ms": WINDOW_SIZE / TARGET_RATE * 1000,
        "channels": CHANNELS,
        "vibration_preprocessing": {
            "type": "Hilbert envelope",
            "bandpass_hz": VIBRATION_BAND,
            "filter": "fourth-order Butterworth, zero-phase",
        },
        "split_policy": "K001-K004 train; K005 validation; disjoint K006 recordings for calibration/test",
        "seed": args.seed,
        "splits": {},
    }

    arrays = {}
    for name, paths in splits.items():
        print(f"{name}: {len(paths)} recordings")
        arrays[name] = build_split(paths, args.output_dir / f"{name}.npy")
        metadata["splits"][name] = {
            "recordings": [str(path.relative_to(args.input_dir)) for path in paths],
            "shape": list(arrays[name].shape),
            "windows": arrays[name].shape[0] // WINDOW_SIZE,
        }

    save_gaf_preview(arrays["id_train"], args.output_dir)
    with (args.output_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Saved metadata and GAF preview to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Add artificial outer-ring damage to the healthy Paderborn ID distribution.

KA01/KA03/KA05/KA06 train, KA07 validates, and disjoint KA09 recordings
calibrate/test alongside the corresponding healthy-bearing splits.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from preprocess_bearing_data import (
    CONDITIONS,
    SOURCE_RATE,
    WINDOW_SIZE,
    all_recordings,
    build_split,
    read_channels,
    save_gaf_preview,
)


KNOWN_TRAIN = ("KA01", "KA03", "KA05", "KA06")
KNOWN_VALIDATION = "KA07"
KNOWN_HELD_OUT = "KA09"


def held_out_recordings(input_dir: Path, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    calibration, test = [], []
    for condition in CONDITIONS:
        indices = rng.permutation(np.arange(1, 21))
        calibration.extend(
            input_dir / KNOWN_HELD_OUT / f"{condition}_{KNOWN_HELD_OUT}_{index}.mat"
            for index in indices[:10]
        )
        test.extend(
            input_dir / KNOWN_HELD_OUT / f"{condition}_{KNOWN_HELD_OUT}_{index}.mat"
            for index in indices[10:]
        )
    return calibration, test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("data/bearing_data/extracted"))
    parser.add_argument("--healthy-dir", type=Path, default=Path("data/bearing_data/processed_2k_128"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/bearing_data/processed_semantic_shift_2k_128"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with (args.healthy_dir / "metadata.json").open() as handle:
        healthy_metadata = json.load(handle)
    damaged_paths = {
        "id_train": all_recordings(args.input_dir, KNOWN_TRAIN),
        "id_validation": all_recordings(args.input_dir, (KNOWN_VALIDATION,)),
    }
    damaged_paths["id_calibration"], damaged_paths["id_test"] = held_out_recordings(args.input_dir, args.seed)

    metadata = {
        key: healthy_metadata[key]
        for key in ("source_rate_hz", "target_rate_hz", "window_size", "window_duration_ms", "channels", "vibration_preprocessing")
    }
    metadata.update({
        "split_policy": "healthy plus artificial outer-ring damage; remaining damage mechanisms are OOD",
        "known_damage_train": KNOWN_TRAIN,
        "known_damage_validation": KNOWN_VALIDATION,
        "known_damage_held_out": KNOWN_HELD_OUT,
        "seed": args.seed,
        "splits": {},
    })

    for split, paths in damaged_paths.items():
        complete_paths = []
        for path in paths:
            lengths = [values.size for values in read_channels(path).values()]
            if min(lengths) < SOURCE_RATE * 4:
                print(f"Skipping incomplete recording: {path}")
            else:
                complete_paths.append(path)
        paths = complete_paths
        print(f"Known-damage {split}: {len(paths)} complete recordings")
        damaged = build_split(paths, args.output_dir / f"known_damage_{split}.npy")
        healthy = np.load(args.healthy_dir / f"{split}.npy")
        combined = np.concatenate([healthy, damaged])
        np.save(args.output_dir / f"{split}.npy", combined)
        records = healthy_metadata["splits"][split]["recordings"] + [str(path.relative_to(args.input_dir)) for path in paths]
        metadata["splits"][split] = {
            "recordings": records,
            "shape": list(combined.shape),
            "windows": combined.shape[0] // WINDOW_SIZE,
        }
        print(f"Combined {split}: {combined.shape}, {combined.shape[0] // WINDOW_SIZE} windows")

    train = np.load(args.output_dir / "id_train.npy")
    save_gaf_preview(train, args.output_dir)
    with (args.output_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Saved semantic-shift dataset to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Benchmark Paderborn healthy versus damaged bearings with SMC energy.

Run from the repository root after preprocessing and training:

    venv/bin/python bayesian_flow_networks/examples/evaluate_paderborn_ood.py
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as th
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from preprocess_bearing_data import CONDITIONS, WINDOW_SIZE
from torch_bfn.modality import GramianAngularField
from torch_bfn.ood import SMCInpaintingDetector
from torch_bfn.utils import EMA
from torch_bfn.utils_train import build_model_from_config, load_config


ARTIFICIAL = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09", "KI01", "KI03", "KI05", "KI07", "KI08"}


def condition_of(record: str) -> str:
    name = Path(record).name
    return next(condition for condition in CONDITIONS if name.startswith(condition))


def select_windows(values: np.ndarray, records: list, counts: list, seed: int):
    rng = np.random.default_rng(seed)
    selected, metadata = [], []
    offset = 0
    for index, (record, count) in enumerate(zip(records, counts)):
        recording = values[offset:offset + 62 * WINDOW_SIZE].reshape(62, WINDOW_SIZE, 3)
        offset += 62 * WINDOW_SIZE
        for window in rng.choice(62, size=count, replace=False):
            selected.append(recording[window].T)
            metadata.append({
                "bearing": Path(record).parts[0],
                "condition": condition_of(record),
                "recording": record,
                "window": int(window),
            })
    assert offset == values.shape[0]
    return th.from_numpy(np.stack(selected)), metadata


def id_counts(records: list) -> list:
    counts = [2] * len(records)
    for condition in CONDITIONS:
        indices = [index for index, record in enumerate(records) if condition_of(record) == condition]
        for index in indices[:5]:
            counts[index] += 1
    return counts


def load_model(config_path: str):
    net = build_model_from_config(config_path)
    cfg = load_config(config_path)
    checkpoint = th.load(cfg["output"]["saved_model_path"], map_location="cpu", weights_only=True)
    ema = EMA()
    ema.load_state_dict({key[4:]: value for key, value in checkpoint.items() if key.startswith("net.")})
    return ema.ema_copy(net).cuda(0).eval(), cfg


def bootstrap_ci(labels: np.ndarray, scores: np.ndarray, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(2000):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) == 2:
            values.append(roc_auc_score(labels[indices], scores[indices]))
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="bayesian_flow_networks/configs/unet_vdm/paderborn_gaf.yaml")
    parser.add_argument("--data-dir", type=Path, default=Path("data/bearing_data/processed_2k_128"))
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--num-particles", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    with (args.data_dir / "metadata.json").open() as handle:
        id_metadata = json.load(handle)
    with (args.data_dir / "ood_selected_metadata.json").open() as handle:
        ood_metadata = json.load(handle)

    calibration, calibration_meta = select_windows(
        np.load(args.data_dir / "id_calibration.npy", mmap_mode="r"),
        id_metadata["splits"]["id_calibration"]["recordings"],
        id_counts(id_metadata["splits"]["id_calibration"]["recordings"]),
        seed=10,
    )
    id_test, id_meta = select_windows(
        np.load(args.data_dir / "id_test.npy", mmap_mode="r"),
        id_metadata["splits"]["id_test"]["recordings"],
        id_counts(id_metadata["splits"]["id_test"]["recordings"]),
        seed=11,
    )
    ood, ood_meta = select_windows(
        np.load(args.data_dir / "ood_selected.npy", mmap_mode="r"),
        ood_metadata["recordings"],
        [1] * len(ood_metadata["recordings"]),
        seed=12,
    )
    assert len(calibration) == len(id_test) == len(ood) == 100

    net, cfg = load_model(args.config)
    transform = GramianAngularField.load(cfg["output"]["transform_path"])
    detector = SMCInpaintingDetector(
        net,
        transform=transform,
        num_steps=args.num_steps,
        num_particles=args.num_particles,
        sigma_1=cfg["training"]["sigma_1"],
        num_blocks=cfg["inpainting"]["num_blocks"],
        batch_size=args.batch_size,
        device_str="cuda:0",
    )
    print("Calibrating on 100 held-out healthy windows", flush=True)
    threshold = detector.calibrate(calibration)
    print(f"Calibration threshold: {threshold:.6f}; scoring ID test windows", flush=True)
    id_result = detector.score(id_test, return_diagnostics=True)
    print("Scoring damaged-bearing windows", flush=True)
    ood_result = detector.score(ood, return_diagnostics=True)

    scores = np.concatenate([id_result["energy"], ood_result["energy"]])
    labels = np.concatenate([np.zeros(100, dtype=int), np.ones(100, dtype=int)])
    auroc = roc_auc_score(labels, scores)
    ci_low, ci_high = bootstrap_ci(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)
    summary = {
        "settings": {
            "num_steps": args.num_steps,
            "num_particles": args.num_particles,
            "num_blocks": cfg["inpainting"]["num_blocks"],
            "calibration_quantile": detector.quantile,
            "n_calibration": 100,
            "n_id": 100,
            "n_ood": 100,
        },
        "threshold": threshold,
        "auroc": float(auroc),
        "auroc_ci_95": [ci_low, ci_high],
        "aupr": float(average_precision_score(labels, scores)),
        "id_false_positive_rate": float((id_result["energy"] > threshold).mean()),
        "ood_detection_rate": float((ood_result["energy"] > threshold).mean()),
        "id_mean_energy": float(id_result["energy"].mean()),
        "ood_mean_energy": float(ood_result["energy"].mean()),
        "id_min_ess": float(id_result["min_ess"].min()),
        "ood_min_ess": float(ood_result["min_ess"].min()),
        "subgroups": {},
    }
    ood_bearings = np.array([item["bearing"] for item in ood_meta])
    ood_conditions = np.array([item["condition"] for item in ood_meta])
    groups = {
        "artificial_damage": np.isin(ood_bearings, list(ARTIFICIAL)),
        "real_damage": ~np.isin(ood_bearings, list(ARTIFICIAL)),
        **{condition: ood_conditions == condition for condition in CONDITIONS},
    }
    for name, selected in groups.items():
        group_scores = np.concatenate([id_result["energy"], ood_result["energy"][selected]])
        group_labels = np.concatenate([np.zeros(100, dtype=int), np.ones(selected.sum(), dtype=int)])
        summary["subgroups"][name] = {
            "n_ood": int(selected.sum()),
            "auroc": float(roc_auc_score(group_labels, group_scores)),
        }

    output_prefix = Path("outputs/paderborn_smc_ood")
    with output_prefix.with_name(output_prefix.name + "_benchmark.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    with output_prefix.with_name(output_prefix.name + "_scores.csv").open("w", newline="") as handle:
        fields = ["split", "bearing", "condition", "recording", "window", "energy", "reconstruction_loss", "min_ess", "mean_ess"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, metadata, result in [("id", id_meta, id_result), ("ood", ood_meta, ood_result)]:
            for index, item in enumerate(metadata):
                writer.writerow({
                    "split": split,
                    **item,
                    **{key: float(result[key][index]) for key in fields[5:]},
                })

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, label=f"AUROC = {auroc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Paderborn SMC OOD detection")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    axes[1].boxplot([id_result["energy"], ood_result["energy"]], tick_labels=["Healthy (ID)", "Damaged (OOD)"])
    axes[1].axhline(threshold, color="red", linestyle="--", label="ID 95% threshold")
    axes[1].set(ylabel="SMC energy", title="Energy distributions")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_prefix.with_name(output_prefix.name + "_benchmark.png"), dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

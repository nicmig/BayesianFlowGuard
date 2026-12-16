"""Evaluate semantic-shift OOD detection with PCA/k-NN on SMC energy paths.

ID contains healthy bearings and artificial outer-ring damage. OOD contains all
remaining damage mechanisms. PCA and neighbors fit only ID reference paths;
thresholds use separate ID calibration paths.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as th
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors

from preprocess_bearing_data import CONDITIONS, WINDOW_SIZE
from torch_bfn.modality import GramianAngularField
from torch_bfn.ood import SMCInpaintingDetector
from torch_bfn.utils import EMA
from torch_bfn.utils_train import build_model_from_config, load_config


KNOWN_OUTER = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09"}
ARTIFICIAL = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09", "KI01", "KI03", "KI05", "KI07", "KI08"}


def condition_of(record: str) -> str:
    name = Path(record).name
    return next(condition for condition in CONDITIONS if name.startswith(condition))


def id_group(record: str) -> tuple:
    bearing = Path(record).parts[0]
    category = "healthy" if bearing.startswith("K0") else "artificial_outer"
    return condition_of(record), category


def ood_group(bearing: str) -> str:
    if bearing in ARTIFICIAL:
        return "artificial_inner"
    if bearing.startswith("KA"):
        return "real_outer"
    if bearing.startswith("KB"):
        return "real_combined"
    return "real_inner"


def select_id_windows(values, records, total, seed, window_pool):
    rng = np.random.default_rng(seed)
    groups = {}
    for index, record in enumerate(records):
        groups.setdefault(id_group(record), []).append(index)
    group_names = sorted(groups)
    base, remainder = divmod(total, len(group_names))
    selected, metadata = [], []
    for group_index, group in enumerate(group_names):
        indices = groups[group]
        group_total = base + int(group_index < remainder)
        count_base, count_remainder = divmod(group_total, len(indices))
        shuffled = rng.permutation(indices)
        extra = set(shuffled[:count_remainder])
        for index in indices:
            count = count_base + int(index in extra)
            record = records[index]
            recording = values[index * 62 * WINDOW_SIZE:(index + 1) * 62 * WINDOW_SIZE].reshape(62, WINDOW_SIZE, 3)
            for window in rng.choice(window_pool, size=count, replace=False):
                selected.append(recording[window].T)
                metadata.append({
                    "bearing": Path(record).parts[0],
                    "condition": condition_of(record),
                    "id_category": id_group(record)[1],
                    "recording": record,
                    "window": int(window),
                })
    assert len(selected) == total
    return th.from_numpy(np.stack(selected)), metadata


def select_ood_windows(values, records, seed=12):
    rng = np.random.default_rng(seed)
    selected, metadata = [], []
    for index, record in enumerate(records):
        bearing = Path(record).parts[0]
        if bearing in KNOWN_OUTER:
            continue
        recording = values[index * 62 * WINDOW_SIZE:(index + 1) * 62 * WINDOW_SIZE].reshape(62, WINDOW_SIZE, 3)
        for window in rng.choice(62, size=2, replace=False):
            selected.append(recording[window].T)
            metadata.append({
                "bearing": bearing,
                "condition": condition_of(record),
                "ood_group": ood_group(bearing),
                "recording": record,
                "window": int(window),
            })
    assert len(selected) == 152
    return th.from_numpy(np.stack(selected)), metadata


def load_model(config_path: str):
    cfg = load_config(config_path)
    net = build_model_from_config(config_path)
    checkpoint = th.load(cfg["output"]["saved_model_path"], map_location="cpu", weights_only=True)
    ema = EMA()
    ema.load_state_dict({key[4:]: value for key, value in checkpoint.items() if key.startswith("net.")})
    return ema.ema_copy(net).cuda(0).eval(), cfg


def path_diagnostics(detector, data, description):
    print(f"Scoring {len(data)} {description} windows", flush=True)
    result = detector.score(data, return_diagnostics=True)
    assert np.isfinite(result["energy_path"]).all()
    assert np.allclose(result["energy_path"].sum(axis=1), result["energy"], rtol=1e-5, atol=1e-6)
    return result


def bootstrap_ci(labels, scores, seed=42):
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(1000):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) == 2:
            values.append(roc_auc_score(labels[indices], scores[indices]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def metrics(labels, scores, threshold=None):
    result = {
        "auroc": float(roc_auc_score(labels, scores)),
        "auroc_ci_95": bootstrap_ci(labels, scores),
        "aupr": float(average_precision_score(labels, scores)),
    }
    if threshold is not None:
        result.update({
            "threshold": float(threshold),
            "id_false_positive_rate": float((scores[labels == 0] > threshold).mean()),
            "ood_detection_rate": float((scores[labels == 1] > threshold).mean()),
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="bayesian_flow_networks/configs/unet_vdm/paderborn_semantic_shift_gaf.yaml")
    parser.add_argument("--data-dir", type=Path, default=Path("data/bearing_data/processed_semantic_shift_2k_128"))
    parser.add_argument("--ood-data", type=Path, default=Path("data/bearing_data/processed_2k_128/ood_selected.npy"))
    parser.add_argument("--ood-metadata", type=Path, default=Path("data/bearing_data/processed_2k_128/ood_selected_metadata.json"))
    parser.add_argument("--num-steps", type=int, default=20)
    parser.add_argument("--num-particles", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 20])
    args = parser.parse_args()

    with (args.data_dir / "metadata.json").open() as handle:
        metadata = json.load(handle)
    with args.ood_metadata.open() as handle:
        ood_metadata = json.load(handle)
    calibration_values = np.load(args.data_dir / "id_calibration.npy", mmap_mode="r")
    calibration_records = metadata["splits"]["id_calibration"]["recordings"]
    reference, _ = select_id_windows(calibration_values, calibration_records, 100, 10, np.arange(31))
    calibration, _ = select_id_windows(calibration_values, calibration_records, 100, 11, np.arange(31, 62))
    id_test, id_meta = select_id_windows(
        np.load(args.data_dir / "id_test.npy", mmap_mode="r"),
        metadata["splits"]["id_test"]["recordings"],
        152,
        12,
        np.arange(62),
    )
    ood, ood_meta = select_ood_windows(np.load(args.ood_data, mmap_mode="r"), ood_metadata["recordings"])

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
    reference_result = path_diagnostics(detector, reference, "ID reference")
    calibration_result = path_diagnostics(detector, calibration, "ID threshold calibration")
    id_result = path_diagnostics(detector, id_test, "held-out ID test")
    ood_result = path_diagnostics(detector, ood, "unseen-damage OOD")

    reference_paths = reference_result["energy_path"]
    median = np.median(reference_paths, axis=0)
    mad = np.median(np.abs(reference_paths - median), axis=0)
    scale = np.maximum(1.4826 * mad, 1e-6)
    pca = PCA(n_components=0.95, svd_solver="full")
    reference_reduced = pca.fit_transform((reference_paths - median) / scale)
    max_k = max(args.k_values)
    if max_k > len(reference_reduced):
        raise ValueError("k cannot exceed the number of ID reference paths")
    neighbors = NearestNeighbors(n_neighbors=max_k).fit(reference_reduced)

    def distances(paths):
        reduced = pca.transform((paths - median) / scale)
        return neighbors.kneighbors(reduced, return_distance=True)[0]

    calibration_distances = distances(calibration_result["energy_path"])
    id_distances = distances(id_result["energy_path"])
    ood_distances = distances(ood_result["energy_path"])
    labels = np.concatenate([np.zeros(len(id_test), dtype=int), np.ones(len(ood), dtype=int)])
    id_energy = id_result["energy"]
    ood_energy = ood_result["energy"]
    energy_scores = np.concatenate([id_energy, ood_energy])
    summary = {
        "id_definition": "healthy bearings plus artificial outer-ring damage",
        "settings": {
            "num_steps": args.num_steps,
            "num_particles": args.num_particles,
            "num_blocks": cfg["inpainting"]["num_blocks"],
            "n_reference": len(reference),
            "n_calibration": len(calibration),
            "n_id": len(id_test),
            "n_ood": len(ood),
            "calibration_quantile": 0.95,
            "pca_components": int(pca.n_components_),
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        },
        "energy_baseline": metrics(labels, energy_scores),
        "k_results": {},
        "subgroups": {},
    }

    for k in args.k_values:
        calibration_scores = calibration_distances[:, :k].mean(axis=1)
        id_scores = id_distances[:, :k].mean(axis=1)
        ood_scores = ood_distances[:, :k].mean(axis=1)
        scores = np.concatenate([id_scores, ood_scores])
        threshold = np.quantile(calibration_scores, 0.95)
        summary["k_results"][str(k)] = metrics(labels, scores, threshold)
        summary["subgroups"][str(k)] = {}
        ood_groups = np.array([item["ood_group"] for item in ood_meta])
        for group in sorted(set(ood_groups)):
            selected = ood_groups == group
            group_scores = np.concatenate([id_scores, ood_scores[selected]])
            group_labels = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(selected.sum(), dtype=int)])
            summary["subgroups"][str(k)][group] = {
                "n_ood": int(selected.sum()),
                "auroc": float(roc_auc_score(group_labels, group_scores)),
            }

    output_prefix = Path("outputs/paderborn_semantic_shift_knn")
    with output_prefix.with_name(output_prefix.name + "_benchmark.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    np.savez_compressed(
        output_prefix.with_name(output_prefix.name + "_paths.npz"),
        reference_paths=reference_paths,
        calibration_paths=calibration_result["energy_path"],
        id_paths=id_result["energy_path"],
        ood_paths=ood_result["energy_path"],
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        path_median=median,
        path_scale=scale,
    )
    fields = ["split", "bearing", "condition", "recording", "window", "energy"] + [f"knn_k{k}" for k in args.k_values]
    with output_prefix.with_name(output_prefix.name + "_scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, items, energies, distance_values in [
            ("id", id_meta, id_energy, id_distances),
            ("ood", ood_meta, ood_energy, ood_distances),
        ]:
            for index, item in enumerate(items):
                writer.writerow({
                    "split": split,
                    **item,
                    "energy": float(energies[index]),
                    **{f"knn_k{k}": float(distance_values[index, :k].mean()) for k in args.k_values},
                })

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    k_aurocs = [summary["k_results"][str(k)]["auroc"] for k in args.k_values]
    axes[0].plot(args.k_values, k_aurocs, marker="o", label="PCA/k-NN energy paths")
    axes[0].axhline(summary["energy_baseline"]["auroc"], color="black", linestyle="--", label="Scalar energy")
    axes[0].axhline(0.5, color="gray", linestyle=":", alpha=0.7)
    axes[0].set(xlabel="k nearest ID paths", ylabel="AUROC", title="Semantic-shift OOD detection")
    axes[0].legend()
    axes[0].grid(alpha=0.2)
    for k in args.k_values:
        scores = np.concatenate([id_distances[:, :k].mean(axis=1), ood_distances[:, :k].mean(axis=1)])
        fpr, tpr, _ = roc_curve(labels, scores)
        axes[1].plot(fpr, tpr, label=f"k={k}: {summary['k_results'][str(k)]['auroc']:.3f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC across k")
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_prefix.with_name(output_prefix.name + "_benchmark.png"), dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

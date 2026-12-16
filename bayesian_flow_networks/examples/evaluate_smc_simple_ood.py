"""Evaluate simple robust-deviation SMC scores on MNIST versus image OOD data.

Run from the repository root after collecting the ID reference:

    venv/bin/python bayesian_flow_networks/examples/evaluate_smc_simple_ood.py
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch as th
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torchvision import datasets, transforms

from cnt_data import image_transform
from collect_smc_id_reference import FEATURE_NAMES, file_sha256, load_model
from torch_bfn.ood.simple import COMBINED_SCORE, LOG_EVIDENCE_BASELINE, simple_smc_scores
from torch_bfn.speed_inpainting import smc_inpaint


SEED_OFFSETS = {
    "id_calibration": 0,
    "id_test": 100,
    "kmnist": 200,
    "fashionmnist": 300,
}


def fpr_at_95_tpr(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores)
    index = np.searchsorted(tpr, 0.95, side="left")
    return float(fpr[min(index, len(fpr) - 1)])


def collect_split(
    split_name: str,
    dataset,
    sample_indices: np.ndarray,
    shared_mask: th.Tensor,
    net,
    smc_config: dict,
    times: np.ndarray,
    device: th.device,
    batch_size: int,
    base_seed: int,
    output_dir: Path,
    id_median: np.ndarray,
    id_mad: np.ndarray,
    epsilon: float,
):
    num_samples = len(sample_indices)
    traces = np.empty((num_samples, len(times), len(FEATURE_NAMES)), dtype=np.float32)
    resampled = np.empty((num_samples, len(times)), dtype=bool)
    sample_batches = np.empty(num_samples, dtype=np.int64)
    batch_seeds = []

    for batch_index, start in enumerate(range(0, num_samples, batch_size)):
        indices = sample_indices[start:start + batch_size]
        current_batch_size = len(indices)
        batch = th.stack([dataset[int(index)][0] for index in indices])
        mask = shared_mask.repeat(current_batch_size, 1)
        seed = base_seed + batch_index
        batch_seeds.append(seed)
        th.manual_seed(seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(seed)
        result = smc_inpaint(
            net,
            batch,
            mask,
            num_steps=smc_config["num_steps"],
            num_particles=smc_config["num_particles"],
            sigma_1=smc_config["sigma_1"],
            eta=smc_config["eta"],
            weight_temp=smc_config["weight_temp"],
            device_str=str(device),
            dtype_str=smc_config["dtype"],
            collect_trace=True,
        )
        values = (
            result.trace.incremental_log_evidence,
            result.trace.ess_normalised,
            result.trace.weight_entropy,
            result.trace.particle_variance,
        )
        traces[start:start + current_batch_size] = np.stack(
            [value.T.cpu().numpy() for value in values], axis=-1
        )
        resampled[start:start + current_batch_size] = result.trace.resampled.T.cpu().numpy()
        sample_batches[start:start + current_batch_size] = batch_index
        th.testing.assert_close(
            result.trace.incremental_log_evidence.sum(dim=0),
            result.log_evidence,
            rtol=0,
            atol=0,
        )
        print(f"{split_name}: collected {start + current_batch_size}/{num_samples} (seed {seed})", flush=True)

    if not np.isfinite(traces).all():
        raise RuntimeError(f"Non-finite values encountered in {split_name} traces.")
    deviations, scores = simple_smc_scores(
        traces, id_median, id_mad, epsilon=epsilon, max_deviation=5.0
    )
    score_names = tuple(scores)
    score_matrix = np.column_stack([scores[name] for name in score_names])
    total_log_evidence = traces[:, :, 0].sum(axis=1)
    labels = np.array([dataset[int(index)][1] for index in sample_indices], dtype=np.int64)
    output_path = output_dir / f"{split_name}.npz"
    np.savez_compressed(
        output_path,
        traces=traces,
        resampled=resampled,
        deviations=deviations.astype(np.float32),
        scores=score_matrix,
        score_names=np.array(score_names),
        total_log_evidence=total_log_evidence,
        sample_indices=sample_indices,
        labels=labels,
        sample_batches=sample_batches,
        batch_seeds=np.array(batch_seeds, dtype=np.int64),
        times=times,
        feature_names=np.array(FEATURE_NAMES),
    )
    print(f"Saved {output_path}", flush=True)
    return scores


def metric_row(
    ood_name: str,
    score_name: str,
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    threshold: float,
) -> dict:
    labels = np.concatenate([np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)])
    scores = np.concatenate([id_scores, ood_scores])
    return {
        "ood_dataset": ood_name,
        "score": score_name,
        "auroc": float(roc_auc_score(labels, scores)),
        "auprc": float(average_precision_score(labels, scores)),
        "fpr95": fpr_at_95_tpr(labels, scores),
        "calibration_threshold": float(threshold),
        "id_test_fpr_at_calibration_threshold": float((id_scores > threshold).mean()),
        "ood_tpr_at_calibration_threshold": float((ood_scores > threshold).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-prefix", type=Path, default=Path("outputs/smc_id_reference_mnist"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smc_simple_ood"))
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--id-selection-seed", type=int, default=20261212)
    parser.add_argument("--ood-selection-seed", type=int, default=20261213)
    parser.add_argument("--smc-base-seed", type=int, default=20261300)
    parser.add_argument("--calibration-quantile", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument("--device", default="cuda:0" if th.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_samples < 1 or args.batch_size < 1 or not 0 < args.calibration_quantile < 1:
        raise ValueError("Counts must be positive and the calibration quantile must be between 0 and 1.")

    reference_config_path = args.reference_prefix.with_name(args.reference_prefix.name + "_config.json")
    with reference_config_path.open() as handle:
        reference_config = json.load(handle)
    with np.load(args.reference_prefix.with_suffix(".npz")) as reference:
        id_median = reference["median"]
        id_mad = reference["mad"]
        reference_indices = reference["sample_indices"]
        times = reference["times"]
        reference_features = reference["feature_names"]
        shared_mask = th.from_numpy(reference["masks"][0].astype(np.float32))
    if tuple(reference_features) != FEATURE_NAMES:
        raise ValueError("Reference feature order does not match the scoring implementation.")

    device = th.device(args.device)
    shared_mask = shared_mask.to(device)
    net, cfg, checkpoint_path = load_model(reference_config["checkpoint"]["config_path"], device)
    checkpoint_hash = file_sha256(checkpoint_path)
    if checkpoint_hash != reference_config["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint hash differs from the ID reference checkpoint.")
    smc_config = reference_config["smc"]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda image: image_transform(image, cfg["training"]["quantize_bins"])),
    ])
    mnist = datasets.MNIST(root="data", train=False, download=False, transform=transform)
    remaining_indices = np.setdiff1d(np.arange(len(mnist)), reference_indices)
    rng = np.random.default_rng(args.id_selection_seed)
    selected_id = rng.choice(remaining_indices, size=2 * args.num_samples, replace=False)
    calibration_indices = np.sort(selected_id[:args.num_samples])
    test_indices = np.sort(selected_id[args.num_samples:])
    if np.intersect1d(calibration_indices, test_indices).size:
        raise RuntimeError("ID calibration and test subsets overlap.")

    ood_rng = np.random.default_rng(args.ood_selection_seed)
    ood_indices = np.sort(ood_rng.choice(len(mnist), size=args.num_samples, replace=False))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_scores = {}
    split_indices = {
        "id_calibration": calibration_indices,
        "id_test": test_indices,
        "kmnist": ood_indices,
        "fashionmnist": ood_indices,
    }
    split_datasets = {
        "id_calibration": mnist,
        "id_test": mnist,
        "kmnist": datasets.KMNIST(root="data", train=False, download=False, transform=transform),
        "fashionmnist": datasets.FashionMNIST(root="data", train=False, download=False, transform=transform),
    }

    for split_name in ("id_calibration", "id_test"):
        split_scores[split_name] = collect_split(
            split_name,
            split_datasets[split_name],
            split_indices[split_name],
            shared_mask,
            net,
            smc_config,
            times,
            device,
            args.batch_size,
            args.smc_base_seed + SEED_OFFSETS[split_name],
            args.output_dir,
            id_median,
            id_mad,
            args.epsilon,
        )

    score_names = tuple(split_scores["id_calibration"])
    thresholds = {
        name: float(np.quantile(split_scores["id_calibration"][name], args.calibration_quantile))
        for name in score_names
    }
    print("ID-calibration thresholds: " + json.dumps(thresholds), flush=True)
    rows = []
    for ood_name in ("kmnist", "fashionmnist"):
        split_scores[ood_name] = collect_split(
            ood_name,
            split_datasets[ood_name],
            split_indices[ood_name],
            shared_mask,
            net,
            smc_config,
            times,
            device,
            args.batch_size,
            args.smc_base_seed + SEED_OFFSETS[ood_name],
            args.output_dir,
            id_median,
            id_mad,
            args.epsilon,
        )
        for score_name in score_names:
            row = metric_row(
                ood_name,
                score_name,
                split_scores["id_test"][score_name],
                split_scores[ood_name][score_name],
                thresholds[score_name],
            )
            rows.append(row)
            print(json.dumps(row), flush=True)

    metrics_path = args.output_dir / "metrics.csv"
    with metrics_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "reference": {
            "archive": str(args.reference_prefix.with_suffix(".npz")),
            "config": str(reference_config_path),
            "checkpoint_sha256": checkpoint_hash,
            "median_mad_source": "ID reference only",
        },
        "scoring": {
            "formula": "abs((value - ID_median) / (1.4826 * ID_MAD + epsilon))",
            "epsilon": args.epsilon,
            "max_deviation": 5.0,
            "feature_aggregation": "unweighted mean over timesteps",
            "combined_aggregation": "unweighted mean over all features and timesteps",
            "baseline": "negative sum of incremental log-evidence; higher means more OOD",
            "score_names": score_names,
            "combined_score_name": COMBINED_SCORE,
            "log_evidence_baseline_name": LOG_EVIDENCE_BASELINE,
        },
        "calibration": {
            "source": "separate held-out MNIST ID calibration subset only",
            "quantile": args.calibration_quantile,
            "thresholds": thresholds,
        },
        "data": {
            "num_samples_per_split": args.num_samples,
            "id_selection_seed": args.id_selection_seed,
            "ood_selection_seed": args.ood_selection_seed,
            "reference_indices_excluded_from_id_evaluation": True,
            "sample_indices": {name: indices.tolist() for name, indices in split_indices.items()},
            "datasets": {
                "id_calibration": "MNIST train=False",
                "id_test": "MNIST train=False",
                "kmnist": "KMNIST train=False",
                "fashionmnist": "FashionMNIST train=False",
            },
        },
        "smc": smc_config,
        "seeds": {
            "base": args.smc_base_seed,
            "split_offsets": SEED_OFFSETS,
            "batch_rule": "base + split_offset + batch_index",
        },
        "metrics": rows,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Saved {metrics_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()

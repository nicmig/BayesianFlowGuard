"""Aggregate MNIST SMC robustness runs and generate numerical-stability reports.

Run after evaluate_smc_robustness.py sweep:

    venv/bin/python bayesian_flow_networks/examples/report_smc_robustness.py
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from evaluate_smc_robustness import (
    OOD_DATASETS,
    PRIMARY_SCORE,
    configuration_registry,
    load_archive,
)
from evaluate_smc_simple_ood import metric_row
from report_smc_diagnostics import FEATURE_TITLES, curve_statistics, markdown_table
from torch_bfn.ood.robustness import bootstrap_auroc_ci, robustness_gate
from torch_bfn.ood.simple import (
    COMBINED_SCORE,
    LOG_EVIDENCE_BASELINE,
    RECONSTRUCTION_BASELINE,
    simple_smc_scores,
)


SCORE_TITLES = {
    **FEATURE_TITLES,
    COMBINED_SCORE: "Combined robust deviation",
    LOG_EVIDENCE_BASELINE: "−Total log-evidence",
    RECONSTRUCTION_BASELINE: "Final reconstruction MSE",
}
DISPLAY_DATASETS = {"kmnist": "KMNIST", "fashionmnist": "FashionMNIST"}
COMPARISON_SCORES = (COMBINED_SCORE, LOG_EVIDENCE_BASELINE, RECONSTRUCTION_BASELINE)
REASONABLE_CONFIGS = {
    "primary",
    "particles_032",
    "particles_064",
    "particles_200",
    "mask_blocks_02",
    "mask_blocks_04",
    "mask_blocks_14",
    "mask_shift_00_02",
    "mask_shift_02_00",
    "mask_shift_02_02",
    "resampling_systematic",
    "resampling_stratified",
}


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def discover_runs(root_dir):
    runs = []
    for path in sorted(root_dir.glob("selection_*/**/inference_*/summary.json")):
        with path.open() as handle:
            runs.append((path.parent, json.load(handle)))
    if not runs:
        raise ValueError(f"No finalized runs found under {root_dir}.")
    return runs


def row_metadata(summary, run_dir):
    config = summary["run_config"]
    experiment = config["experiment"]
    return {
        "config_id": experiment["config_id"],
        "axis": experiment["axis"],
        "num_particles": experiment["num_particles"],
        "num_blocks": experiment["num_blocks"],
        "mask_offset": "-".join(str(value) for value in experiment["mask_offset"]),
        "resampling": experiment["resampling_method"],
        "selection_replicate": config["selection_replicate"],
        "inference_seed": config["inference_seed"],
        "num_samples": config["data"]["num_samples_per_split"],
        "num_steps": config["smc"]["num_steps"],
        "run_dir": str(run_dir),
    }


def flatten_metrics(runs):
    metric_rows, control_rows = [], []
    for run_dir, summary in runs:
        metadata = row_metadata(summary, run_dir)
        metric_rows.extend([{**metadata, **row} for row in summary["metrics"]])
        control_rows.extend([
            {**metadata, **row} for row in summary["id_control_metrics"]
        ])
    return metric_rows, control_rows


def aggregate_metrics(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["config_id"], row["ood_dataset"], row["score"])].append(row)
    aggregated = []
    for (config_id, ood_dataset, score), values in sorted(groups.items()):
        first = values[0]
        aggregated.append({
            "config_id": config_id,
            "axis": first["axis"],
            "num_particles": first["num_particles"],
            "num_blocks": first["num_blocks"],
            "mask_offset": first["mask_offset"],
            "resampling": first["resampling"],
            "ood_dataset": ood_dataset,
            "score": score,
            "n_runs": len(values),
            "n_selection_replicates": len({row["selection_replicate"] for row in values}),
            **{
                f"{metric}_mean": float(np.mean([row[metric] for row in values]))
                for metric in (
                    "auroc",
                    "auprc",
                    "fpr95",
                    "id_test_fpr_at_calibration_threshold",
                    "ood_tpr_at_calibration_threshold",
                )
            },
            **{
                f"{metric}_std": float(np.std([row[metric] for row in values]))
                for metric in ("auroc", "auprc", "fpr95")
            },
            "auroc_min": float(np.min([row["auroc"] for row in values])),
            "auroc_max": float(np.max([row["auroc"] for row in values])),
        })
    return aggregated


def cross_seed_metrics(runs):
    groups = defaultdict(list)
    for run_dir, summary in runs:
        config = summary["run_config"]
        key = (config["selection_replicate"], config["experiment"]["config_id"])
        groups[key].append((run_dir, summary))
    rows = []
    for group in groups.values():
        if len(group) < 2:
            continue
        for source_dir, source in group:
            reference = load_archive(
                source_dir / "reference_statistics.npz"
            )
            scoring = source["run_config"]["scoring"]
            for target_dir, target in group:
                if source_dir == target_dir:
                    continue
                target_scores = {}
                for split_name in ("id_test",) + OOD_DATASETS:
                    data = load_archive(target_dir / f"{split_name}.npz")
                    _, target_scores[split_name] = simple_smc_scores(
                        data["traces"],
                        reference["median"],
                        reference["mad"],
                        epsilon=scoring["epsilon"],
                        max_deviation=scoring["max_deviation"],
                        reconstruction_mse=data["reconstruction_mse"],
                    )
                for ood_name in OOD_DATASETS:
                    for score_name in source["score_names"]:
                        row = metric_row(
                            ood_name,
                            score_name,
                            target_scores["id_test"][score_name],
                            target_scores[ood_name][score_name],
                            source["calibration"]["thresholds"][score_name],
                        )
                        rows.append({
                            **row_metadata(target, target_dir),
                            "reference_seed": source["run_config"]["inference_seed"],
                            "target_seed": target["run_config"]["inference_seed"],
                            **row,
                        })
    return rows


def score_stability(runs):
    groups = defaultdict(list)
    for run_dir, summary in runs:
        config = summary["run_config"]
        key = (config["selection_replicate"], config["experiment"]["config_id"])
        groups[key].append((run_dir, summary))
    rank_rows, variability_rows = [], []
    for (selection_replicate, config_id), group in groups.items():
        if len(group) < 2:
            continue
        group = sorted(group, key=lambda item: item[1]["run_config"]["inference_seed"])
        for split_name in ("id_test",) + OOD_DATASETS:
            archives = [load_archive(run_dir / f"{split_name}.npz") for run_dir, _ in group]
            score_names = [str(name) for name in archives[0]["score_names"]]
            for score_index, score_name in enumerate(score_names):
                values = np.stack([
                    archive["scores"][:, score_index] for archive in archives
                ])
                correlations = []
                for first in range(len(values)):
                    for second in range(first + 1, len(values)):
                        correlation = spearmanr(values[first], values[second]).statistic
                        if np.isfinite(correlation):
                            correlations.append(correlation)
                rank_rows.append({
                    "selection_replicate": selection_replicate,
                    "config_id": config_id,
                    "split": split_name,
                    "score": score_name,
                    "n_seeds": len(values),
                    "spearman_mean": float(np.mean(correlations)) if correlations else float("nan"),
                    "spearman_min": float(np.min(correlations)) if correlations else float("nan"),
                })
                sample_std = values.std(axis=0)
                variability_rows.append({
                    "selection_replicate": selection_replicate,
                    "config_id": config_id,
                    "split": split_name,
                    "score": score_name,
                    "n_seeds": len(values),
                    "sample_seed_std_mean": float(sample_std.mean()),
                    "sample_seed_std_median": float(np.median(sample_std)),
                    "sample_seed_std_max": float(sample_std.max()),
                })
    return rank_rows, variability_rows


def confidence_intervals(runs, n_bootstrap):
    rows = []
    for run_dir, summary in runs:
        if summary["run_config"]["experiment"]["config_id"] != "primary":
            continue
        metadata = row_metadata(summary, run_dir)
        id_test = load_archive(run_dir / "id_test.npz")
        score_names = [str(name) for name in id_test["score_names"]]
        score_index = score_names.index(PRIMARY_SCORE)
        id_scores = id_test["scores"][:, score_index]
        for ood_name in OOD_DATASETS:
            ood = load_archive(run_dir / f"{ood_name}.npz")
            lower, upper = bootstrap_auroc_ci(
                id_scores,
                ood["scores"][:, score_index],
                n_bootstrap=n_bootstrap,
                seed=20264000 + 100 * metadata["inference_seed"] + len(rows),
            )
            rows.append({
                **metadata,
                "ood_dataset": ood_name,
                "score": PRIMARY_SCORE,
                "n_bootstrap": n_bootstrap,
                "auroc_ci_lower": lower,
                "auroc_ci_upper": upper,
            })
    return rows


def cost_rows(runs):
    rows = []
    for run_dir, summary in runs:
        metadata = row_metadata(summary, run_dir)
        collection = summary["collection"]
        rows.append({
            **metadata,
            "runtime_seconds_total": sum(
                values["runtime_seconds"] for values in collection.values()
            ),
            "runtime_seconds_per_sample": sum(
                values["runtime_seconds"] for values in collection.values()
            ) / sum(
                summary["run_config"]["data"]["num_samples_per_split"]
                for _ in collection
            ),
            "peak_memory_bytes": max(
                values["peak_memory_bytes"] for values in collection.values()
            ),
        })
    return rows


def aggregate_values(rows, config_ids, ood_name, score_name, value_name="auroc_mean"):
    values = []
    for config_id in config_ids:
        matches = [
            row for row in rows
            if row["config_id"] == config_id
            and row["ood_dataset"] == ood_name
            and row["score"] == score_name
        ]
        if matches:
            values.append(float(np.mean([row[value_name] for row in matches])))
        else:
            values.append(np.nan)
    return np.array(values)


def plot_particle_and_cost(aggregated, costs, output_dir):
    registry = configuration_registry()
    config_ids = ["primary"] + [
        config_id for config_id, value in registry.items() if value["axis"] == "particles"
    ]
    available = {row["config_id"] for row in costs}
    config_ids = [config_id for config_id in config_ids if config_id in available]
    config_ids = sorted(config_ids, key=lambda key: registry[key]["num_particles"])
    particles = [registry[key]["num_particles"] for key in config_ids]
    figure, axes = plt.subplots(2, 2, figsize=(16, 11))
    for column, ood_name in enumerate(OOD_DATASETS):
        axis = axes[0, column]
        for score_name in COMPARISON_SCORES:
            values = aggregate_values(aggregated, config_ids, ood_name, score_name)
            axis.plot(particles, values, marker="o", label=SCORE_TITLES[score_name])
        axis.set(
            title=f"Particle sensitivity — {DISPLAY_DATASETS[ood_name]}",
            xlabel="Particles",
            ylabel="AUROC",
            xscale="log",
            ylim=(0, 1.05),
        )
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    runtime = [
        np.mean([
            row["runtime_seconds_per_sample"] for row in costs if row["config_id"] == config_id
        ])
        for config_id in config_ids
    ]
    memory = [
        max([
            row["peak_memory_bytes"] for row in costs if row["config_id"] == config_id
        ]) / 1024 ** 3
        for config_id in config_ids
    ]
    axes[1, 0].plot(particles, runtime, marker="o")
    axes[1, 0].set(xlabel="Particles", ylabel="Seconds per sample", xscale="log", title="Inference cost")
    axes[1, 0].grid(alpha=0.2)
    axes[1, 1].plot(particles, memory, marker="o")
    axes[1, 1].set(xlabel="Particles", ylabel="Peak GPU memory (GiB)", xscale="log", title="Peak memory")
    axes[1, 1].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "particle_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_categorical_factors(aggregated, output_dir):
    registry = configuration_registry()
    factor_groups = (
        ("mask_granularity", ["primary", "mask_blocks_02", "mask_blocks_04", "mask_blocks_14"]),
        ("mask_realisation", ["primary", "mask_shift_00_02", "mask_shift_02_00", "mask_shift_02_02"]),
        ("resampling", ["primary", "resampling_systematic", "resampling_stratified"]),
    )
    figure, axes = plt.subplots(3, 2, figsize=(18, 16))
    for row_index, (axis_name, config_ids) in enumerate(factor_groups):
        labels = [key.replace(f"{axis_name}_", "") for key in config_ids]
        for column, ood_name in enumerate(OOD_DATASETS):
            axis = axes[row_index, column]
            width = 0.25
            positions = np.arange(len(config_ids))
            for score_index, score_name in enumerate(COMPARISON_SCORES):
                values = aggregate_values(aggregated, config_ids, ood_name, score_name)
                axis.bar(
                    positions + (score_index - 1) * width,
                    values,
                    width,
                    label=SCORE_TITLES[score_name],
                )
            axis.set_xticks(positions, labels, rotation=15)
            axis.set(title=f"{axis_name} — {DISPLAY_DATASETS[ood_name]}", ylabel="AUROC", ylim=(0, 1.05))
            axis.grid(axis="y", alpha=0.2)
            axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "mask_and_resampling_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def primary_runs(runs):
    return [
        (run_dir, summary) for run_dir, summary in runs
        if summary["run_config"]["experiment"]["config_id"] == "primary"
        and summary["run_config"]["selection_replicate"] == 0
    ]


def plot_seed_stability(runs, metric_rows, control_rows, output_dir):
    selected = primary_runs(runs)
    seeds = sorted(summary["run_config"]["inference_seed"] for _, summary in selected)
    figure, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ood_name in OOD_DATASETS:
        values = [
            np.mean([
                row["auroc"] for row in metric_rows
                if row["config_id"] == "primary"
                and row["selection_replicate"] == 0
                and row["inference_seed"] == seed
                and row["ood_dataset"] == ood_name
                and row["score"] == PRIMARY_SCORE
            ])
            for seed in seeds
        ]
        axes[0].plot(seeds, values, marker="o", label=DISPLAY_DATASETS[ood_name])
    axes[0].set(title="Primary combined score across SMC seeds", xlabel="Inference seed", ylabel="AUROC", ylim=(0, 1.05))
    axes[0].grid(alpha=0.2)
    axes[0].legend()
    control_values = [
        np.mean([
            row["auroc"] for row in control_rows
            if row["config_id"] == "primary"
            and row["selection_replicate"] == 0
            and row["inference_seed"] == seed
            and row["score"] == PRIMARY_SCORE
        ])
        for seed in seeds
    ]
    axes[1].plot(seeds, control_values, marker="o")
    axes[1].axhline(0.5, color="black", linestyle="--", label="Chance")
    axes[1].set(title="MNIST ID-versus-ID negative control", xlabel="Inference seed", ylabel="AUROC", ylim=(0, 1.05))
    axes[1].grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "seed_stability.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def averaged_curves(run_subset, split_name):
    medians, q25s, q75s, resampling = [], [], [], []
    for run_dir, _ in run_subset:
        archive = load_archive(run_dir / f"{split_name}.npz")
        median, q25, q75 = curve_statistics(archive["traces"])
        medians.append(median)
        q25s.append(q25)
        q75s.append(q75)
        resampling.append(archive["resampled"].mean(axis=0))
    return (
        np.mean(medians, axis=0),
        np.mean(q25s, axis=0),
        np.mean(q75s, axis=0),
        np.mean(resampling, axis=0),
    )


def plot_primary_diagnostics(runs, output_dir):
    selected = primary_runs(runs)
    times = load_archive(selected[0][0] / "id_test.npz")["times"]
    id_median, id_q25, id_q75, id_resampled = averaged_curves(selected, "id_test")
    figure, axes = plt.subplots(5, 2, figsize=(17, 19), sharex=True)
    for column, ood_name in enumerate(OOD_DATASETS):
        ood_median, ood_q25, ood_q75, ood_resampled = averaged_curves(selected, ood_name)
        for feature_index, feature_name in enumerate(FEATURE_TITLES):
            axis = axes[feature_index, column]
            axis.fill_between(times, id_q25[:, feature_index], id_q75[:, feature_index], color="C0", alpha=0.18)
            axis.fill_between(times, ood_q25[:, feature_index], ood_q75[:, feature_index], color="C1", alpha=0.16)
            axis.plot(times, id_median[:, feature_index], color="C0", label="MNIST ID")
            axis.plot(times, ood_median[:, feature_index], color="C1", label=DISPLAY_DATASETS[ood_name])
            axis.set(title=f"{FEATURE_TITLES[feature_name]} — {DISPLAY_DATASETS[ood_name]}", ylabel=feature_name)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        axes[4, column].plot(times, id_resampled, color="C0", label="MNIST ID")
        axes[4, column].plot(times, ood_resampled, color="C1", label=DISPLAY_DATASETS[ood_name])
        axes[4, column].set(title="Resampling frequency", xlabel="Inference time", ylabel="Fraction resampled", ylim=(-0.05, 1.05))
        axes[4, column].grid(alpha=0.2)
    figure.suptitle("Primary configuration: mean of per-seed sample statistics")
    figure.tight_layout()
    figure.savefig(output_dir / "primary_diagnostic_curves.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_primary_scores(runs, output_dir):
    selected = primary_runs(runs)
    score_names = selected[0][1]["score_names"]
    figure, axes = plt.subplots(len(score_names), 2, figsize=(17, 4 * len(score_names)))
    for column, ood_name in enumerate(OOD_DATASETS):
        for row_index, score_name in enumerate(score_names):
            id_values, ood_values, thresholds = [], [], []
            for run_dir, summary in selected:
                id_archive = load_archive(run_dir / "id_test.npz")
                ood_archive = load_archive(run_dir / f"{ood_name}.npz")
                id_values.append(id_archive["scores"][:, row_index])
                ood_values.append(ood_archive["scores"][:, row_index])
                thresholds.append(summary["calibration"]["thresholds"][score_name])
            id_values = np.concatenate(id_values)
            ood_values = np.concatenate(ood_values)
            lower = min(id_values.min(), ood_values.min())
            upper = max(id_values.max(), ood_values.max())
            bins = np.linspace(lower, upper, 31) if upper > lower else 20
            axis = axes[row_index, column]
            axis.hist(id_values, bins=bins, alpha=0.55, color="C0", label="MNIST ID")
            axis.hist(ood_values, bins=bins, alpha=0.5, color="C1", label=DISPLAY_DATASETS[ood_name])
            axis.axvline(np.median(thresholds), color="black", linestyle="--", label="Median ID threshold")
            axis.set(title=f"{SCORE_TITLES[score_name]} — {DISPLAY_DATASETS[ood_name]}", ylabel="Seed-sample observations")
            axis.grid(alpha=0.15)
            axis.legend(fontsize=8)
    figure.suptitle("Primary score distributions pooled across seeds for visualization")
    figure.tight_layout()
    figure.savefig(output_dir / "primary_score_distributions.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def plot_representative_traces(runs, output_dir):
    run_dir, _ = primary_runs(runs)[0]
    id_test = load_archive(run_dir / "id_test.npz")
    id_median, id_q25, id_q75 = curve_statistics(id_test["traces"])
    rows = []
    for ood_name in OOD_DATASETS:
        archive = load_archive(run_dir / f"{ood_name}.npz")
        score_names = [str(name) for name in archive["score_names"]]
        combined_index = score_names.index(COMBINED_SCORE)
        log_index = score_names.index(LOG_EVIDENCE_BASELINE)
        mse_index = score_names.index(RECONSTRUCTION_BASELINE)
        selected = np.argsort(-archive["scores"][:, combined_index], kind="stable")[:3]
        figure, axes = plt.subplots(4, len(selected), figsize=(6 * len(selected), 14), sharex=True, squeeze=False)
        for column, position in enumerate(selected):
            rows.append({
                "ood_dataset": ood_name,
                "rank": column + 1,
                "sample_index": int(archive["sample_indices"][position]),
                "combined": float(archive["scores"][position, combined_index]),
                "negative_total_log_evidence": float(archive["scores"][position, log_index]),
                "final_reconstruction_mse": float(archive["scores"][position, mse_index]),
            })
            for feature_index in range(4):
                axis = axes[feature_index, column]
                axis.fill_between(archive["times"], id_q25[:, feature_index], id_q75[:, feature_index], color="C0", alpha=0.2)
                axis.plot(archive["times"], id_median[:, feature_index], color="C0", label="MNIST ID")
                axis.plot(archive["times"], archive["traces"][position, :, feature_index], color="C1", label=DISPLAY_DATASETS[ood_name])
                axis.set(ylabel=list(FEATURE_TITLES)[feature_index])
                axis.grid(alpha=0.2)
                if feature_index == 0:
                    axis.set_title(f"Rank {column + 1}, sample {archive['sample_indices'][position]}")
                    axis.legend(fontsize=8)
                if feature_index == 3:
                    axis.set_xlabel("Inference time")
        figure.tight_layout()
        figure.savefig(output_dir / f"representative_traces_{ood_name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    write_csv(output_dir / "representative_traces.csv", rows)


def evaluate_gate(metric_rows, control_rows, cross_rows):
    primary = [
        row["auroc"] for row in metric_rows
        if row["config_id"] == "primary" and row["score"] == PRIMARY_SCORE
    ]
    controls = [
        row["auroc"] for row in control_rows
        if row["config_id"] == "primary" and row["score"] == PRIMARY_SCORE
    ]
    factors = [
        row["auroc"] for row in metric_rows
        if row["config_id"] in REASONABLE_CONFIGS and row["score"] == PRIMARY_SCORE
    ]
    cross = [
        row["auroc"] for row in cross_rows
        if row["config_id"] == "primary" and row["score"] == PRIMARY_SCORE
    ]
    if not all((primary, controls, factors, cross)):
        return {"passed": False, "status": "incomplete: multiple inference seeds are required"}
    return robustness_gate(primary, controls, factors, cross)


def write_summary_report(runs, aggregated, control_rows, cross_rows, gate, output_dir):
    primary = [
        row for row in aggregated
        if row["config_id"] == "primary" and row["score"] in COMPARISON_SCORES
    ]
    primary_table = markdown_table(
        ["OOD", "Score", "AUROC mean±std", "AUPRC mean", "FPR95 mean"],
        [
            [
                DISPLAY_DATASETS[row["ood_dataset"]],
                SCORE_TITLES[row["score"]],
                f"{row['auroc_mean']:.4f} ± {row['auroc_std']:.4f}",
                f"{row['auprc_mean']:.4f}",
                f"{row['fpr95_mean']:.4f}",
            ]
            for row in primary
        ],
    )
    controls = [
        row for row in control_rows
        if row["config_id"] == "primary" and row["score"] == PRIMARY_SCORE
    ]
    cross = [
        row for row in cross_rows
        if row["config_id"] == "primary" and row["score"] == PRIMARY_SCORE
    ]
    report = f"""# MNIST SMC numerical-robustness report

The primary score is `{PRIMARY_SCORE}`. Every configuration and inference seed has
an ID-only reference and a separate ID-only calibration threshold. Raw traces,
masks, indices, seeds, checkpoint hashes, final hidden-region MSE, runtime, and
memory are retained in the run manifests.

## Robustness gate

```json
{json.dumps(gate, indent=2)}
```

The gate requires mean primary AUROC at least 0.8, every primary and reasonable
factor AUROC above chance, ID-control AUROCs within 0.1 of chance, and every
cross-seed reference evaluation above chance. These checks address numerical
stability and do not imply superiority to either simple baseline.

## Primary metrics

{primary_table}

Primary ID-control mean AUROC: {np.mean([row['auroc'] for row in controls]):.4f}.
Cross-seed primary minimum AUROC: {min([row['auroc'] for row in cross], default=float('nan')):.4f}.

## Artifacts

- [Particle sensitivity and cost](particle_sensitivity.png)
- [Mask and resampling sensitivity](mask_and_resampling_sensitivity.png)
- [Inference-seed stability and ID controls](seed_stability.png)
- [Primary diagnostic curves](primary_diagnostic_curves.png)
- [Primary score distributions](primary_score_distributions.png)
- [Representative KMNIST traces](representative_traces_kmnist.png)
- [Representative FashionMNIST traces](representative_traces_fashionmnist.png)

Full per-run and aggregated AUROC/AUPRC/FPR95 values, baseline operating points,
cross-seed results, confidence intervals, rank stability, per-sample seed variance,
reference health, and clipped-deviation fractions are saved alongside this report.
"""
    with (output_dir / "robustness_report.md").open("w") as handle:
        handle.write(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, default=Path("outputs/smc_robustness_mnist"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if args.n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive.")
    output_dir = args.output_dir or args.root_dir / "report"
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(args.root_dir)

    metric_rows, control_rows = flatten_metrics(runs)
    cross_rows = cross_seed_metrics(runs)
    aggregated = aggregate_metrics(metric_rows)
    rank_rows, variability_rows = score_stability(runs)
    ci_rows = confidence_intervals(runs, args.n_bootstrap)
    costs = cost_rows(runs)
    gate = evaluate_gate(metric_rows, control_rows, cross_rows)
    write_csv(output_dir / "metrics_per_run.csv", metric_rows)
    write_csv(output_dir / "metrics_aggregated.csv", aggregated)
    write_csv(output_dir / "id_control_metrics.csv", control_rows)
    write_csv(output_dir / "cross_seed_metrics.csv", cross_rows)
    write_csv(output_dir / "rank_stability.csv", rank_rows)
    write_csv(output_dir / "score_variability.csv", variability_rows)
    write_csv(output_dir / "confidence_intervals.csv", ci_rows)
    write_csv(output_dir / "inference_cost.csv", costs)
    health = [
        {
            **row_metadata(summary, run_dir),
            "reference_health": summary["reference_health"],
            "clipped_deviation_fraction": summary["clipped_deviation_fraction"],
        }
        for run_dir, summary in runs
    ]
    with (output_dir / "reference_health.json").open("w") as handle:
        json.dump(health, handle, indent=2)
    with (output_dir / "robustness_gate.json").open("w") as handle:
        json.dump(gate, handle, indent=2)

    plot_particle_and_cost(aggregated, costs, output_dir)
    plot_categorical_factors(aggregated, output_dir)
    plot_seed_stability(runs, metric_rows, control_rows, output_dir)
    plot_primary_diagnostics(runs, output_dir)
    plot_primary_scores(runs, output_dir)
    plot_representative_traces(runs, output_dir)
    write_summary_report(runs, aggregated, control_rows, cross_rows, gate, output_dir)
    print(f"Saved robustness report under {output_dir}")


if __name__ == "__main__":
    main()

"""Generate Phase 4 diagnostic figures and tables from saved SMC evaluations.

Run from the repository root after evaluate_smc_simple_ood.py:

    venv/bin/python bayesian_flow_networks/examples/report_smc_diagnostics.py
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages


DATASETS = ("kmnist", "fashionmnist")
DISPLAY_DATASETS = {"kmnist": "KMNIST", "fashionmnist": "FashionMNIST"}
FEATURE_TITLES = {
    "incremental_log_evidence": "Incremental log-evidence",
    "ess_normalised": "Normalised ESS",
    "weight_entropy": "Weight entropy",
    "particle_variance": "Weighted particle variance",
}
SCORE_TITLES = {
    **FEATURE_TITLES,
    "combined": "Combined robust deviation",
    "negative_total_log_evidence": "−Total log-evidence",
}
BASELINE = "negative_total_log_evidence"


def load_split(path: Path):
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def curve_statistics(traces: np.ndarray):
    median = np.median(traces, axis=0)
    q25, q75 = np.percentile(traces, [25, 75], axis=0)
    return median, q25, q75


def plot_diagnostic_curves(id_test, reference, splits, output_dir: Path):
    figure, axes = plt.subplots(5, 2, figsize=(17, 19), sharex=True)
    times = id_test["times"]
    feature_names = id_test["feature_names"]
    id_median, id_q25, id_q75 = curve_statistics(id_test["traces"])
    for column, dataset_name in enumerate(DATASETS):
        split = splits[dataset_name]
        ood_median, ood_q25, ood_q75 = curve_statistics(split["traces"])
        for feature_index, feature_name in enumerate(feature_names):
            axis = axes[feature_index, column]
            axis.fill_between(times, id_q25[:, feature_index], id_q75[:, feature_index], color="C0", alpha=0.18)
            axis.fill_between(times, ood_q25[:, feature_index], ood_q75[:, feature_index], color="C1", alpha=0.16)
            axis.plot(times, id_median[:, feature_index], color="C0", label="MNIST ID test median/IQR")
            axis.plot(times, ood_median[:, feature_index], color="C1", label=f"{DISPLAY_DATASETS[dataset_name]} median/IQR")
            axis.plot(times, reference["median"][:, feature_index], color="black", linestyle="--", linewidth=1, label="ID reference median")
            axis.set(title=f"{FEATURE_TITLES[feature_name]} — {DISPLAY_DATASETS[dataset_name]}", ylabel=feature_name)
            axis.grid(alpha=0.2)
            axis.legend(fontsize=8)
        axis = axes[4, column]
        axis.plot(times, id_test["resampled"].mean(axis=0), color="C0", label="MNIST ID test")
        axis.plot(times, split["resampled"].mean(axis=0), color="C1", label=DISPLAY_DATASETS[dataset_name])
        axis.plot(times, reference["resampled"].mean(axis=0), color="black", linestyle="--", linewidth=1, label="ID reference")
        axis.set(
            title=f"Resampling frequency — {DISPLAY_DATASETS[dataset_name]}",
            xlabel="Inference time",
            ylabel="Fraction resampled",
            ylim=(-0.05, 1.05),
        )
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    for feature_index in range(4):
        axes[feature_index, 0].set_xlabel("Inference time")
        axes[feature_index, 1].set_xlabel("Inference time")
    figure.suptitle("Non-greedy SMC diagnostic curves")
    figure.tight_layout()
    figure.savefig(output_dir / "diagnostic_curves.png", dpi=160, bbox_inches="tight")
    return figure


def plot_score_distributions(id_test, splits, metrics, output_dir: Path):
    score_names = id_test["score_names"]
    figure, axes = plt.subplots(len(score_names), 2, figsize=(17, 22))
    for column, dataset_name in enumerate(DATASETS):
        split = splits[dataset_name]
        for row, score_name in enumerate(score_names):
            axis = axes[row, column]
            id_values = id_test["scores"][:, row]
            ood_values = split["scores"][:, row]
            lower = min(id_values.min(), ood_values.min())
            upper = max(id_values.max(), ood_values.max())
            bins = np.linspace(lower, upper, 31) if upper > lower else 20
            axis.hist(id_values, bins=bins, alpha=0.55, color="C0", label="MNIST ID test")
            axis.hist(ood_values, bins=bins, alpha=0.5, color="C1", label=DISPLAY_DATASETS[dataset_name])
            threshold = next(
                item["calibration_threshold"]
                for item in metrics
                if item["ood_dataset"] == dataset_name and item["score"] == score_name
            )
            axis.axvline(threshold, color="black", linestyle="--", linewidth=1, label="ID calibration threshold")
            axis.set(title=f"{SCORE_TITLES[score_name]} — {DISPLAY_DATASETS[dataset_name]}", ylabel="Samples")
            axis.grid(alpha=0.15)
            if row == 0:
                axis.legend(fontsize=8)
    for axis in axes[-1, :]:
        axis.set_xlabel("Score (higher means more OOD)")
    figure.suptitle("SMC score distributions")
    figure.tight_layout()
    figure.savefig(output_dir / "score_distributions.png", dpi=160, bbox_inches="tight")
    return figure


def plot_metric_comparison(metrics, score_names, output_dir: Path):
    metric_definitions = (("auroc", "AUROC"), ("auprc", "AUPRC"), ("fpr95", "FPR at 95% TPR"))
    figure, axes = plt.subplots(3, 2, figsize=(18, 13))
    positions = np.arange(len(score_names))
    labels = [SCORE_TITLES[name].replace("Weighted particle variance", "Particle variance") for name in score_names]
    for column, dataset_name in enumerate(DATASETS):
        dataset_rows = [row for row in metrics if row["ood_dataset"] == dataset_name]
        for row_index, (metric_name, metric_title) in enumerate(metric_definitions):
            axis = axes[row_index, column]
            values = [next(item[metric_name] for item in dataset_rows if item["score"] == name) for name in score_names]
            colors = ["C3" if name == BASELINE else "C0" for name in score_names]
            axis.bar(positions, values, color=colors)
            axis.set_xticks(positions, labels, rotation=25, ha="right")
            axis.set(title=f"{metric_title} — {DISPLAY_DATASETS[dataset_name]}", ylim=(0, 1.05))
            axis.grid(axis="y", alpha=0.2)
            for position, value in zip(positions, values):
                axis.text(position, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
    figure.suptitle("OOD metrics: SMC profile scores versus total log-evidence (red)")
    figure.tight_layout()
    figure.savefig(output_dir / "metric_comparison.png", dpi=160, bbox_inches="tight")
    return figure


def plot_representative_traces(dataset_name, id_test, split, output_dir: Path, count: int):
    score_names = list(split["score_names"])
    combined_index = score_names.index("combined")
    baseline_index = score_names.index(BASELINE)
    selected = np.argsort(-split["scores"][:, combined_index], kind="stable")[:count]
    id_median, id_q25, id_q75 = curve_statistics(id_test["traces"])
    times = split["times"]
    figure, axes = plt.subplots(4, count, figsize=(6 * count, 14), sharex=True, squeeze=False)
    metadata = []
    for column, split_position in enumerate(selected):
        combined_score = split["scores"][split_position, combined_index]
        baseline_score = split["scores"][split_position, baseline_index]
        sample_index = int(split["sample_indices"][split_position])
        metadata.append({
            "ood_dataset": dataset_name,
            "rank": column + 1,
            "split_position": int(split_position),
            "sample_index": sample_index,
            "combined_score": float(combined_score),
            "negative_total_log_evidence": float(baseline_score),
        })
        for feature_index, feature_name in enumerate(split["feature_names"]):
            axis = axes[feature_index, column]
            axis.fill_between(times, id_q25[:, feature_index], id_q75[:, feature_index], color="C0", alpha=0.2, label="MNIST ID IQR")
            axis.plot(times, id_median[:, feature_index], color="C0", label="MNIST ID median")
            axis.plot(times, split["traces"][split_position, :, feature_index], color="C1", label="OOD trace")
            axis.set(ylabel=feature_name)
            axis.grid(alpha=0.2)
            if feature_index == 0:
                axis.set_title(
                    f"Rank {column + 1}; sample {sample_index}\n"
                    f"combined={combined_score:.3f}; −logZ={baseline_score:.3f}"
                )
                axis.legend(fontsize=8)
            if feature_index == 3:
                axis.set_xlabel("Inference time")
    figure.suptitle(f"Highest combined-score {DISPLAY_DATASETS[dataset_name]} traces")
    figure.tight_layout()
    figure.savefig(output_dir / f"representative_traces_{dataset_name}.png", dpi=160, bbox_inches="tight")
    return figure, metadata


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines.extend("| " + " | ".join(str(value) for value in row) + " |" for row in rows)
    return "\n".join(lines)


def write_tables_and_report(id_test, splits, metrics, representatives, summary, output_dir: Path):
    comparison_rows = []
    for dataset_name in DATASETS:
        dataset_metrics = [row for row in metrics if row["ood_dataset"] == dataset_name]
        baseline = next(row for row in dataset_metrics if row["score"] == BASELINE)
        for row in dataset_metrics:
            if row["score"] == BASELINE:
                continue
            comparison_rows.append({
                "ood_dataset": dataset_name,
                "score": row["score"],
                "delta_auroc": row["auroc"] - baseline["auroc"],
                "delta_auprc": row["auprc"] - baseline["auprc"],
                "delta_fpr95": row["fpr95"] - baseline["fpr95"],
            })
    with (output_dir / "baseline_comparison.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    with (output_dir / "representative_traces.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(representatives[0]))
        writer.writeheader()
        writer.writerows(representatives)

    metric_table = markdown_table(
        ["OOD", "Score", "AUROC", "AUPRC", "FPR95"],
        [
            [DISPLAY_DATASETS[row["ood_dataset"]], SCORE_TITLES[row["score"]], f"{row['auroc']:.4f}", f"{row['auprc']:.4f}", f"{row['fpr95']:.4f}"]
            for row in metrics
        ],
    )
    comparison_table = markdown_table(
        ["OOD", "Score", "ΔAUROC", "ΔAUPRC", "ΔFPR95"],
        [
            [DISPLAY_DATASETS[row["ood_dataset"]], SCORE_TITLES[row["score"]], f"{row['delta_auroc']:+.4f}", f"{row['delta_auprc']:+.4f}", f"{row['delta_fpr95']:+.4f}"]
            for row in comparison_rows
        ],
    )
    threshold_table = markdown_table(
        ["Score", "ID-only threshold", "ID test FPR", "KMNIST TPR", "FashionMNIST TPR"],
        [
            [
                SCORE_TITLES[name],
                f"{threshold:.4f}",
                f"{next(row['id_test_fpr_at_calibration_threshold'] for row in metrics if row['ood_dataset'] == 'kmnist' and row['score'] == name):.2f}",
                f"{next(row['ood_tpr_at_calibration_threshold'] for row in metrics if row['ood_dataset'] == 'kmnist' and row['score'] == name):.2f}",
                f"{next(row['ood_tpr_at_calibration_threshold'] for row in metrics if row['ood_dataset'] == 'fashionmnist' and row['score'] == name):.2f}",
            ]
            for name, threshold in summary["calibration"]["thresholds"].items()
        ],
    )
    representative_table = markdown_table(
        ["OOD", "Rank", "Sample index", "Combined score", "−Total log-evidence"],
        [
            [DISPLAY_DATASETS[row["ood_dataset"]], row["rank"], row["sample_index"], f"{row['combined_score']:.4f}", f"{row['negative_total_log_evidence']:.4f}"]
            for row in representatives
        ],
    )
    best_rows = {}
    for dataset_name in DATASETS:
        rows = [row for row in metrics if row["ood_dataset"] == dataset_name]
        best_rows[dataset_name] = max(rows, key=lambda row: row["auroc"])
    combined_kmnist = next(row for row in metrics if row["ood_dataset"] == "kmnist" and row["score"] == "combined")
    baseline_kmnist = next(row for row in metrics if row["ood_dataset"] == "kmnist" and row["score"] == BASELINE)
    combined_fashion = next(row for row in metrics if row["ood_dataset"] == "fashionmnist" and row["score"] == "combined")
    baseline_fashion = next(row for row in metrics if row["ood_dataset"] == "fashionmnist" and row["score"] == BASELINE)
    report = f"""# Phase 4 — Non-greedy SMC diagnostic report

All figures use 100 samples per split and the saved fixed-mask, 100-particle,
100-step multinomial SMC traces. ID curves show the separate MNIST ID test split;
the dashed curve is the independent ID reference median. OOD labels were used only
for evaluation.

## Main finding

Non-greedy SMC diagnostics show measurable empirical ID/OOD separation. The
strongest AUROC for KMNIST is {best_rows['kmnist']['auroc']:.4f} from
{SCORE_TITLES[best_rows['kmnist']['score']]}, and the strongest AUROC for
FashionMNIST is {best_rows['fashionmnist']['auroc']:.4f} from
{SCORE_TITLES[best_rows['fashionmnist']['score']]}.

The combined profile is weaker than total log-evidence on KMNIST
(AUROC {combined_kmnist['auroc']:.4f} versus {baseline_kmnist['auroc']:.4f}).
On FashionMNIST, the combined profile has lower AUROC than the baseline
({combined_fashion['auroc']:.4f} versus {baseline_fashion['auroc']:.4f}) but
slightly lower FPR95 ({combined_fashion['fpr95']:.4f} versus
{baseline_fashion['fpr95']:.4f}). The temporal profile therefore does not show a
consistent advantage over accumulated evidence.

## AUROC, AUPRC, and FPR95

{metric_table}

## Comparison against total log-evidence

Positive ΔAUROC/ΔAUPRC is better; positive ΔFPR95 is worse.

{comparison_table}

## ID-calibration operating points

{threshold_table}

## Representative high-OOD traces

{representative_table}

## Figures

- [ID/OOD diagnostic and resampling curves](diagnostic_curves.png)
- [Score distributions](score_distributions.png)
- [Metric comparison](metric_comparison.png)
- [High-score KMNIST traces](representative_traces_kmnist.png)
- [High-score FashionMNIST traces](representative_traces_fashionmnist.png)

Resampling frequency is 1.0 at every step for ID and OOD samples. No SDE/ODE
features are included.
"""
    with (output_dir / "diagnostic_report.md").open("w") as handle:
        handle.write(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("outputs/smc_simple_ood"))
    parser.add_argument("--reference", type=Path, default=Path("outputs/smc_id_reference_mnist.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/smc_simple_ood/report"))
    parser.add_argument("--num-representatives", type=int, default=3)
    args = parser.parse_args()
    if args.num_representatives < 1:
        raise ValueError("num_representatives must be positive.")

    with (args.input_dir / "summary.json").open() as handle:
        summary = json.load(handle)
    metrics = summary["metrics"]
    id_test = load_split(args.input_dir / "id_test.npz")
    reference = load_split(args.reference)
    splits = {name: load_split(args.input_dir / f"{name}.npz") for name in DATASETS}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    representatives = []
    with PdfPages(args.output_dir / "diagnostic_report.pdf") as pdf:
        figure = plot_diagnostic_curves(id_test, reference, splits, args.output_dir)
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)
        figure = plot_score_distributions(id_test, splits, metrics, args.output_dir)
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)
        figure = plot_metric_comparison(metrics, id_test["score_names"], args.output_dir)
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)
        for dataset_name in DATASETS:
            figure, metadata = plot_representative_traces(
                dataset_name, id_test, splits[dataset_name], args.output_dir, args.num_representatives
            )
            representatives.extend(metadata)
            pdf.savefig(figure, bbox_inches="tight")
            plt.close(figure)
    write_tables_and_report(id_test, splits, metrics, representatives, summary, args.output_dir)
    print(f"Saved diagnostic report and figures under {args.output_dir}")


if __name__ == "__main__":
    main()

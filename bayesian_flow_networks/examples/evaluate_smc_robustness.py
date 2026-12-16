"""Collect and finalize manifest-driven MNIST SMC robustness experiments.

Run from the repository root. The sweep command resumes existing split archives:

    venv/bin/python bayesian_flow_networks/examples/evaluate_smc_robustness.py sweep \
        --experiments primary --inference-seeds 0,1,2
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch as th
from torchvision import datasets, transforms

from cnt_data import image_transform
from collect_smc_id_reference import FEATURE_NAMES, file_sha256, load_model
from evaluate_smc_simple_ood import metric_row
from torch_bfn.ood.simple import (
    COMBINED_SCORE,
    LOG_EVIDENCE_BASELINE,
    RECONSTRUCTION_BASELINE,
    simple_smc_scores,
)
from torch_bfn.speed_inpainting import create_checkerboard_mask, smc_inpaint


SPLITS = ("id_reference", "id_calibration", "id_test", "kmnist", "fashionmnist")
OOD_DATASETS = ("kmnist", "fashionmnist")
SEED_OFFSETS = {
    "id_reference": 0,
    "id_calibration": 1000,
    "id_test": 2000,
    "kmnist": 3000,
    "fashionmnist": 4000,
}
PRIMARY_SCORE = COMBINED_SCORE


def configuration_registry():
    configurations = [
        {
            "config_id": "primary",
            "axis": "primary",
            "num_particles": 100,
            "num_blocks": 7,
            "mask_offset": [0, 0],
            "resampling_method": "multinomial",
        }
    ]
    for particles in (16, 32, 64, 200):
        configurations.append({
            "config_id": f"particles_{particles:03d}",
            "axis": "particles",
            "num_particles": particles,
            "num_blocks": 7,
            "mask_offset": [0, 0],
            "resampling_method": "multinomial",
        })
    for blocks in (2, 4, 14):
        configurations.append({
            "config_id": f"mask_blocks_{blocks:02d}",
            "axis": "mask_granularity",
            "num_particles": 100,
            "num_blocks": blocks,
            "mask_offset": [0, 0],
            "resampling_method": "multinomial",
        })
    for offset_y, offset_x in ((0, 2), (2, 0), (2, 2)):
        configurations.append({
            "config_id": f"mask_shift_{offset_y:02d}_{offset_x:02d}",
            "axis": "mask_realisation",
            "num_particles": 100,
            "num_blocks": 7,
            "mask_offset": [offset_y, offset_x],
            "resampling_method": "multinomial",
        })
    for method in ("systematic", "stratified"):
        configurations.append({
            "config_id": f"resampling_{method}",
            "axis": "resampling",
            "num_particles": 100,
            "num_blocks": 7,
            "mask_offset": [0, 0],
            "resampling_method": method,
        })
    return {configuration["config_id"]: configuration for configuration in configurations}


def parse_int_list(value):
    values = tuple(int(item) for item in value.split(",") if item)
    if not values or any(item < 0 for item in values):
        raise ValueError("Integer lists must contain nonnegative comma-separated values.")
    return values


def parse_str_list(value):
    values = tuple(item for item in value.split(",") if item)
    if not values:
        raise ValueError("Expected a nonempty comma-separated list.")
    return values


def run_directory(root_dir, selection_replicate, config_id, inference_seed):
    return (
        root_dir
        / f"selection_{selection_replicate:03d}"
        / config_id
        / f"inference_{inference_seed:03d}"
    )


def load_archive(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def build_mask(dimensions, num_blocks, mask_offset, device):
    mask = create_checkerboard_mask(
        dimensions,
        num_blocks,
        batch_size=1,
        device=device,
        channels=dimensions[0],
    ).reshape((1,) + tuple(dimensions))
    mask = th.roll(mask, shifts=tuple(mask_offset), dims=(2, 3))
    return mask.flatten(start_dim=1)


def create_datasets(model_config):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(
            lambda image: image_transform(image, model_config["training"]["quantize_bins"])
        ),
    ])
    mnist = datasets.MNIST(root="data", train=False, download=False, transform=transform)
    return {
        "mnist": mnist,
        "kmnist": datasets.KMNIST(root="data", train=False, download=False, transform=transform),
        "fashionmnist": datasets.FashionMNIST(
            root="data", train=False, download=False, transform=transform
        ),
    }


def select_split_indices(datasets_by_name, num_samples, selection_replicate):
    mnist = datasets_by_name["mnist"]
    reference_rng = np.random.default_rng(20261105 + selection_replicate)
    reference_indices = np.sort(
        reference_rng.choice(len(mnist), size=num_samples, replace=False)
    )
    remaining = np.setdiff1d(np.arange(len(mnist)), reference_indices)
    id_rng = np.random.default_rng(20261212 + selection_replicate)
    selected_id = id_rng.choice(remaining, size=2 * num_samples, replace=False)
    ood_rng = np.random.default_rng(20261213 + selection_replicate)
    ood_indices = np.sort(
        ood_rng.choice(len(mnist), size=num_samples, replace=False)
    )
    return {
        "id_reference": reference_indices,
        "id_calibration": np.sort(selected_id[:num_samples]),
        "id_test": np.sort(selected_id[num_samples:]),
        "kmnist": ood_indices,
        "fashionmnist": ood_indices.copy(),
    }


def dataset_for_split(split_name, datasets_by_name):
    return datasets_by_name["mnist" if split_name.startswith("id_") else split_name]


def set_local_seed(seed, device):
    th.random.default_generator.manual_seed(seed)
    if device.type == "cuda":
        with th.cuda.device(device):
            th.cuda.manual_seed(seed)


def run_configuration(
    args,
    experiment,
    inference_seed,
    selection_replicate,
    split_indices,
    model_config,
    checkpoint_path,
    mask,
):
    return {
        "schema_version": 1,
        "experiment": experiment,
        "inference_seed": inference_seed,
        "selection_replicate": selection_replicate,
        "primary_score": PRIMARY_SCORE,
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": file_sha256(checkpoint_path),
            "model_type": "EMA",
            "config_path": args.config,
            "config_sha256": file_sha256(Path(args.config)),
        },
        "data": {
            "normalisation": "[-1, 1]",
            "quantize_bins": model_config["training"]["quantize_bins"],
            "num_samples_per_split": args.num_samples,
            "selection_replicate": selection_replicate,
            "selection_seed_rules": {
                "id_reference": "20261105 + selection_replicate",
                "id_calibration_and_test": "20261212 + selection_replicate",
                "ood": "20261213 + selection_replicate",
            },
            "sample_indices": {
                split_name: indices.tolist()
                for split_name, indices in split_indices.items()
            },
            "datasets": {
                "id_reference": "MNIST train=False",
                "id_calibration": "MNIST train=False",
                "id_test": "MNIST train=False",
                "kmnist": "KMNIST train=False",
                "fashionmnist": "FashionMNIST train=False",
            },
        },
        "mask": {
            "type": "shifted_checkerboard",
            "num_blocks": experiment["num_blocks"],
            "offset_pixels": experiment["mask_offset"],
            "dimensions": list(model_config["inpainting"]["dimensions"]),
            "encoding": "1=hidden, 0=observed",
            "shared_across_samples_and_splits": True,
            "sha256": hashlib.sha256(
                mask.cpu().numpy().astype(np.uint8).tobytes()
            ).hexdigest(),
        },
        "smc": {
            "num_steps": args.num_steps,
            "num_particles": experiment["num_particles"],
            "sigma_1": model_config["training"]["sigma_1"],
            "eta": 1e-4,
            "weight_temp": 1.0,
            "dtype": "float32",
            "device": args.device,
            "batch_size": args.batch_size,
            "resampling": experiment["resampling_method"],
            "resampling_schedule": "every step",
            "adaptive_resampling": False,
            "trace_collection": "before resampling",
        },
        "seeds": {
            "smc_base": args.smc_base_seed,
            "inference_seed": inference_seed,
            "split_offsets": SEED_OFFSETS,
            "batch_rule": (
                "smc_base + 10000 * inference_seed + split_offset + batch_index"
            ),
            "torch_cpu_and_cuda_manual_seeds_set": True,
        },
        "scoring": {
            "formula": "abs((value - ID_median) / (1.4826 * ID_MAD + epsilon))",
            "epsilon": args.epsilon,
            "max_deviation": 5.0,
            "calibration_quantile": args.calibration_quantile,
            "feature_aggregation": "unweighted mean over timesteps",
            "combined_aggregation": "unweighted mean over all features and timesteps",
            "log_evidence_baseline_name": LOG_EVIDENCE_BASELINE,
            "reconstruction_baseline_name": RECONSTRUCTION_BASELINE,
        },
        "arrays": {
            "traces": ["sample", "timestep", "feature"],
            "feature_names": FEATURE_NAMES,
            "times": "update index / num_steps for updates 1 through num_steps - 1",
            "reconstruction_mse": "final hidden-region MSE at t=1 for each sample",
        },
    }


def collect_split(
    split_name,
    dataset,
    sample_indices,
    labels,
    shared_mask,
    net,
    run_config,
    device,
    output_dir,
):
    output_path = output_dir / f"{split_name}.npz"
    if output_path.exists():
        archive = load_archive(output_path)
        if not np.array_equal(archive["sample_indices"], sample_indices):
            raise ValueError(f"Existing {output_path} has inconsistent sample indices.")
        print(f"Skipping completed {output_path}", flush=True)
        return

    num_samples = len(sample_indices)
    smc_config = run_config["smc"]
    num_steps = smc_config["num_steps"]
    num_particles = smc_config["num_particles"]
    batch_size = smc_config["batch_size"]
    inference_seed = run_config["inference_seed"]
    base_seed = run_config["seeds"]["smc_base"]
    times = np.arange(1, num_steps, dtype=np.float32) / num_steps
    traces = np.empty(
        (num_samples, len(times), len(FEATURE_NAMES)), dtype=np.float32
    )
    resampled = np.empty((num_samples, len(times)), dtype=bool)
    reconstruction_mse = np.empty(num_samples, dtype=np.float32)
    sample_batches = np.empty(num_samples, dtype=np.int64)
    batch_seeds = []
    if device.type == "cuda":
        th.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()

    for batch_index, start in enumerate(range(0, num_samples, batch_size)):
        indices = sample_indices[start:start + batch_size]
        current_batch_size = len(indices)
        batch = th.stack([dataset[int(index)][0] for index in indices])
        mask = shared_mask.repeat(current_batch_size, 1)
        seed = (
            base_seed
            + 10000 * inference_seed
            + SEED_OFFSETS[split_name]
            + batch_index
        )
        batch_seeds.append(seed)
        set_local_seed(seed, device)
        result = smc_inpaint(
            net,
            batch,
            mask,
            num_steps=num_steps,
            num_particles=num_particles,
            sigma_1=smc_config["sigma_1"],
            eta=smc_config["eta"],
            weight_temp=smc_config["weight_temp"],
            device_str=str(device),
            dtype_str=smc_config["dtype"],
            collect_trace=True,
            resampling_method=smc_config["resampling"],
        )
        values = (
            result.trace.incremental_log_evidence,
            result.trace.ess_normalised,
            result.trace.weight_entropy,
            result.trace.particle_variance,
        )
        stop = start + current_batch_size
        traces[start:stop] = np.stack(
            [value.T.cpu().numpy() for value in values], axis=-1
        )
        resampled[start:stop] = result.trace.resampled.T.cpu().numpy()
        reconstruction_mse[start:stop] = result.reconstruction_loss.cpu().numpy()
        sample_batches[start:stop] = batch_index
        th.testing.assert_close(
            result.trace.incremental_log_evidence.sum(dim=0),
            result.log_evidence,
            rtol=0,
            atol=0,
        )
        print(
            f"{split_name}: collected {stop}/{num_samples} (seed {seed})",
            flush=True,
        )

    if not np.isfinite(traces).all() or not np.isfinite(reconstruction_mse).all():
        raise RuntimeError(f"Non-finite values encountered in {split_name}.")
    runtime_seconds = time.perf_counter() - started
    peak_memory_bytes = (
        th.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    )
    np.savez_compressed(
        output_path,
        traces=traces,
        resampled=resampled,
        reconstruction_mse=reconstruction_mse,
        total_log_evidence=traces[:, :, 0].sum(axis=1),
        sample_indices=sample_indices,
        labels=labels,
        mask=shared_mask.cpu().numpy().astype(np.uint8)[0],
        sample_batches=sample_batches,
        batch_seeds=np.array(batch_seeds, dtype=np.int64),
        times=times,
        feature_names=np.array(FEATURE_NAMES),
        runtime_seconds=np.float64(runtime_seconds),
        peak_memory_bytes=np.int64(peak_memory_bytes),
    )
    print(f"Saved {output_path}", flush=True)


def collect_run(args, experiment_id, inference_seed, selection_replicate, resources=None):
    registry = configuration_registry()
    if experiment_id not in registry:
        raise ValueError(f"Unknown experiment {experiment_id!r}.")
    experiment = registry[experiment_id]
    if resources is None:
        device = th.device(args.device)
        net, model_config, checkpoint_path = load_model(args.config, device)
        datasets_by_name = create_datasets(model_config)
    else:
        device, net, model_config, checkpoint_path, datasets_by_name = resources

    split_indices = select_split_indices(
        datasets_by_name, args.num_samples, selection_replicate
    )
    dimensions = tuple(model_config["inpainting"]["dimensions"])
    shared_mask = build_mask(
        dimensions, experiment["num_blocks"], experiment["mask_offset"], device
    )
    config = run_configuration(
        args,
        experiment,
        inference_seed,
        selection_replicate,
        split_indices,
        model_config,
        checkpoint_path,
        shared_mask,
    )
    output_dir = run_directory(
        args.root_dir, selection_replicate, experiment_id, inference_seed
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config_path = output_dir / "run_config.json"
    if config_path.exists():
        with config_path.open() as handle:
            existing = json.load(handle)
        if existing != config:
            raise ValueError(f"Existing configuration differs at {config_path}.")
    else:
        with config_path.open("w") as handle:
            json.dump(config, handle, indent=2)

    for split_name in SPLITS:
        dataset = dataset_for_split(split_name, datasets_by_name)
        indices = split_indices[split_name]
        labels = np.array(
            [dataset[int(index)][1] for index in indices], dtype=np.int64
        )
        collect_split(
            split_name,
            dataset,
            indices,
            labels,
            shared_mask,
            net,
            config,
            device,
            output_dir,
        )
    return output_dir


def validate_split(split_name, data, run_config):
    expected_indices = np.array(
        run_config["data"]["sample_indices"][split_name], dtype=np.int64
    )
    if not np.array_equal(data["sample_indices"], expected_indices):
        raise ValueError(f"{split_name} sample indices differ from the manifest.")
    if tuple(str(name) for name in data["feature_names"]) != FEATURE_NAMES:
        raise ValueError(f"{split_name} feature order differs from the scorer.")
    expected_steps = run_config["smc"]["num_steps"] - 1
    expected_shape = (len(expected_indices), expected_steps, len(FEATURE_NAMES))
    if data["traces"].shape != expected_shape:
        raise ValueError(
            f"{split_name} traces have shape {data['traces'].shape}, expected {expected_shape}."
        )
    mask_hash = hashlib.sha256(data["mask"].astype(np.uint8).tobytes()).hexdigest()
    if mask_hash != run_config["mask"]["sha256"]:
        raise ValueError(f"{split_name} mask differs from the run manifest.")


def finalize_run(run_dir):
    with (run_dir / "run_config.json").open() as handle:
        run_config = json.load(handle)
    split_data = {
        split_name: load_archive(run_dir / f"{split_name}.npz")
        for split_name in SPLITS
    }
    for split_name, data in split_data.items():
        validate_split(split_name, data, run_config)
    reference_mask = split_data["id_reference"]["mask"]
    for split_name in SPLITS[1:]:
        if not np.array_equal(split_data[split_name]["mask"], reference_mask):
            raise ValueError(f"{split_name} uses a different mask.")

    traces = split_data["id_reference"]["traces"].astype(np.float64)
    median = np.median(traces, axis=0)
    mad = np.median(np.abs(traces - median[None]), axis=0)
    q25, q75 = np.percentile(traces, [25, 75], axis=0)
    np.savez_compressed(
        run_dir / "reference_statistics.npz",
        median=median,
        mad=mad,
        q25=q25,
        q75=q75,
        times=split_data["id_reference"]["times"],
        feature_names=np.array(FEATURE_NAMES),
    )

    scoring = run_config["scoring"]
    split_scores = {}
    split_deviations = {}
    for split_name, data in split_data.items():
        deviations, scores = simple_smc_scores(
            data["traces"],
            median,
            mad,
            epsilon=scoring["epsilon"],
            max_deviation=scoring["max_deviation"],
            reconstruction_mse=data["reconstruction_mse"],
        )
        split_scores[split_name] = scores
        split_deviations[split_name] = deviations
        score_names = tuple(scores)
        data.update({
            "deviations": deviations.astype(np.float32),
            "scores": np.column_stack([scores[name] for name in score_names]),
            "score_names": np.array(score_names),
        })
        np.savez_compressed(run_dir / f"{split_name}.npz", **data)

    score_names = tuple(split_scores["id_calibration"])
    thresholds = {
        name: float(
            np.quantile(
                split_scores["id_calibration"][name],
                scoring["calibration_quantile"],
            )
        )
        for name in score_names
    }
    metrics = [
        metric_row(
            ood_name,
            score_name,
            split_scores["id_test"][score_name],
            split_scores[ood_name][score_name],
            thresholds[score_name],
        )
        for ood_name in OOD_DATASETS
        for score_name in score_names
    ]
    midpoint = run_config["data"]["num_samples_per_split"] // 2
    if midpoint < 1:
        raise ValueError("ID-versus-ID controls require at least two ID test samples.")
    id_control_metrics = []
    for score_name in score_names:
        values = split_scores["id_test"][score_name]
        control_a, control_b = values[:midpoint], values[midpoint:]
        id_control_metrics.extend([
            metric_row(
                "id_control_b_positive",
                score_name,
                control_a,
                control_b,
                thresholds[score_name],
            ),
            metric_row(
                "id_control_a_positive",
                score_name,
                control_b,
                control_a,
                thresholds[score_name],
            ),
        ])

    summary = {
        "run_config": run_config,
        "artifacts": {
            "reference_statistics": str(run_dir / "reference_statistics.npz"),
            "splits": {
                split_name: str(run_dir / f"{split_name}.npz")
                for split_name in SPLITS
            },
        },
        "calibration": {
            "source": "separate held-out MNIST ID calibration subset only",
            "quantile": scoring["calibration_quantile"],
            "thresholds": thresholds,
        },
        "score_names": score_names,
        "metrics": metrics,
        "id_control_metrics": id_control_metrics,
        "reference_health": {
            "mad_zero_fraction_per_feature": (mad == 0).mean(axis=0).tolist(),
        },
        "clipped_deviation_fraction": {
            split_name: (
                split_deviations[split_name] >= scoring["max_deviation"]
            ).mean(axis=(0, 1)).tolist()
            for split_name in SPLITS
        },
        "collection": {
            split_name: {
                "runtime_seconds": float(split_data[split_name]["runtime_seconds"]),
                "peak_memory_bytes": int(split_data[split_name]["peak_memory_bytes"]),
            }
            for split_name in SPLITS
        },
    }
    with (run_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(f"Finalized {run_dir}", flush=True)
    return summary


def add_common_arguments(parser):
    parser.add_argument(
        "--config",
        default="bayesian_flow_networks/configs/unet_vdm/mnist_unetVDM.yaml",
    )
    parser.add_argument(
        "--root-dir", type=Path, default=Path("outputs/smc_robustness_mnist")
    )
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--smc-base-seed", type=int, default=20263000)
    parser.add_argument("--calibration-quantile", type=float, default=0.95)
    parser.add_argument("--epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--device", default="cuda:0" if th.cuda.is_available() else "cpu"
    )


def validate_common_arguments(args):
    if args.num_samples < 2 or args.num_steps < 2 or args.batch_size < 1:
        raise ValueError(
            "At least two samples, two steps, and one batch item are required."
        )
    if not 0 < args.calibration_quantile < 1 or args.epsilon < 0:
        raise ValueError(
            "Calibration quantile must be in (0, 1) and epsilon must be nonnegative."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    collect_parser = subparsers.add_parser("collect")
    add_common_arguments(collect_parser)
    collect_parser.add_argument("--experiment", required=True)
    collect_parser.add_argument("--inference-seed", type=int, required=True)
    collect_parser.add_argument("--selection-replicate", type=int, default=0)
    finalize_parser = subparsers.add_parser("finalize")
    finalize_parser.add_argument("--run-dir", type=Path, required=True)
    sweep_parser = subparsers.add_parser("sweep")
    add_common_arguments(sweep_parser)
    sweep_parser.add_argument(
        "--experiments",
        default=",".join(configuration_registry()),
    )
    sweep_parser.add_argument("--inference-seeds", default="0,1,2")
    sweep_parser.add_argument("--selection-replicates", default="0")
    args = parser.parse_args()

    if args.command == "finalize":
        finalize_run(args.run_dir)
        return
    validate_common_arguments(args)
    if args.command == "collect":
        run_dir = collect_run(
            args, args.experiment, args.inference_seed, args.selection_replicate
        )
        finalize_run(run_dir)
        return

    experiments = parse_str_list(args.experiments)
    inference_seeds = parse_int_list(args.inference_seeds)
    selection_replicates = parse_int_list(args.selection_replicates)
    registry = configuration_registry()
    unknown = set(experiments) - set(registry)
    if unknown:
        raise ValueError(f"Unknown experiments: {sorted(unknown)}")
    device = th.device(args.device)
    net, model_config, checkpoint_path = load_model(args.config, device)
    datasets_by_name = create_datasets(model_config)
    resources = (device, net, model_config, checkpoint_path, datasets_by_name)
    for selection_replicate in selection_replicates:
        for experiment_id in experiments:
            for inference_seed in inference_seeds:
                run_dir = collect_run(
                    args,
                    experiment_id,
                    inference_seed,
                    selection_replicate,
                    resources=resources,
                )
                finalize_run(run_dir)


if __name__ == "__main__":
    main()

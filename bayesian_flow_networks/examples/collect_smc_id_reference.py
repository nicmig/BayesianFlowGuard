"""Collect fixed-seed MNIST ID reference traces with non-greedy SMC inpainting.

Run from the repository root:

    venv/bin/python bayesian_flow_networks/examples/collect_smc_id_reference.py
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch as th
from torchvision import datasets, transforms

from cnt_data import image_transform
from torch_bfn.speed_inpainting import create_checkerboard_mask, smc_inpaint
from torch_bfn.utils import EMA
from torch_bfn.utils_train import build_model_from_config, load_config


FEATURE_NAMES = (
    "incremental_log_evidence",
    "ess_normalised",
    "weight_entropy",
    "particle_variance",
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(config_path: str, device: th.device):
    cfg = load_config(config_path)
    checkpoint_path = Path(cfg["output"]["saved_model_path"])
    checkpoint = th.load(checkpoint_path, weights_only=True, map_location="cpu")
    net = build_model_from_config(config_path)
    ema = EMA()
    ema.load_state_dict({
        key[len("net."):]: value
        for key, value in checkpoint.items()
        if key.startswith("net.")
    })
    return ema.ema_copy(net).to(device).eval(), cfg, checkpoint_path


def id_statistics(traces: np.ndarray):
    median = np.median(traces, axis=0)
    mad = np.median(np.abs(traces - median[None, :, :]), axis=0)
    q25, q75 = np.percentile(traces, [25, 75], axis=0)
    return median, mad, q25, q75


def plot_reference(
    times: np.ndarray,
    median: np.ndarray,
    q25: np.ndarray,
    q75: np.ndarray,
    resampling_frequency: np.ndarray,
    output_path: Path,
    num_samples: int,
    num_particles: int,
) -> None:
    titles = (
        "Incremental log-evidence",
        "Normalised ESS",
        "Weight entropy",
        "Weighted particle variance",
    )
    figure, axes = plt.subplots(3, 2, figsize=(13, 12))
    for index, axis in enumerate(axes.flat[:4]):
        axis.fill_between(times, q25[:, index], q75[:, index], alpha=0.25, label="ID IQR")
        axis.plot(times, median[:, index], label="ID median")
        axis.set(title=titles[index], xlabel="Inference time", ylabel=FEATURE_NAMES[index])
        axis.grid(alpha=0.2)
        axis.legend()
    resampling_axis = axes.flat[4]
    resampling_axis.plot(times, resampling_frequency)
    resampling_axis.set(
        title="Resampling frequency",
        xlabel="Inference time",
        ylabel="Fraction of samples resampled",
        ylim=(-0.05, 1.05),
    )
    resampling_axis.grid(alpha=0.2)
    axes.flat[5].axis("off")
    figure.suptitle(f"MNIST ID SMC reference: {num_samples} samples, {num_particles} particles")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="bayesian_flow_networks/configs/unet_vdm/mnist_unetVDM.yaml")
    parser.add_argument("--output-prefix", type=Path, default=Path("outputs/smc_id_reference_mnist"))
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--num-particles", type=int, default=100)
    parser.add_argument("--num-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--selection-seed", type=int, default=20261105)
    parser.add_argument("--smc-base-seed", type=int, default=20261211)
    parser.add_argument("--device", default="cuda:0" if th.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.num_samples < 1 or args.num_particles < 1 or args.num_steps < 2 or args.batch_size < 1:
        raise ValueError("Sample, particle, and batch counts must be positive; num_steps must be at least 2.")

    device = th.device(args.device)
    net, cfg, checkpoint_path = load_model(args.config, device)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda image: image_transform(image, cfg["training"]["quantize_bins"])),
    ])
    dataset = datasets.MNIST(root="data", train=False, download=False, transform=transform)
    rng = np.random.default_rng(args.selection_seed)
    sample_indices = np.sort(rng.choice(len(dataset), size=args.num_samples, replace=False))
    labels = np.array([dataset[index][1] for index in sample_indices], dtype=np.int64)

    dimensions = tuple(cfg["inpainting"]["dimensions"])
    num_blocks = cfg["inpainting"]["num_blocks"]
    shared_mask = create_checkerboard_mask(
        dimensions,
        num_blocks,
        batch_size=1,
        device=device,
        channels=dimensions[0],
    )
    num_features = len(FEATURE_NAMES)
    num_trace_steps = args.num_steps - 1
    traces = np.empty((args.num_samples, num_trace_steps, num_features), dtype=np.float32)
    resampled = np.empty((args.num_samples, num_trace_steps), dtype=bool)
    sample_batches = np.empty(args.num_samples, dtype=np.int64)
    batch_seeds = []

    for batch_index, start in enumerate(range(0, args.num_samples, args.batch_size)):
        indices = sample_indices[start:start + args.batch_size]
        current_batch_size = len(indices)
        batch = th.stack([dataset[int(index)][0] for index in indices])
        mask = shared_mask.repeat(current_batch_size, 1)
        seed = args.smc_base_seed + batch_index
        batch_seeds.append(seed)
        th.manual_seed(seed)
        if th.cuda.is_available():
            th.cuda.manual_seed_all(seed)
        result = smc_inpaint(
            net,
            batch,
            mask,
            num_steps=args.num_steps,
            num_particles=args.num_particles,
            sigma_1=cfg["training"]["sigma_1"],
            eta=1e-4,
            weight_temp=1.0,
            device_str=str(device),
            dtype_str="float32",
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
        print(f"Collected {start + current_batch_size}/{args.num_samples} samples (seed {seed})", flush=True)

    if not np.isfinite(traces).all():
        raise RuntimeError("Non-finite values encountered in the ID reference traces.")
    median, mad, q25, q75 = id_statistics(traces)
    times = np.arange(1, args.num_steps, dtype=np.float32) / args.num_steps
    resampling_frequency = resampled.mean(axis=0)
    masks = np.repeat(shared_mask.cpu().numpy().astype(np.uint8), args.num_samples, axis=0)

    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    archive_path = args.output_prefix.with_suffix(".npz")
    config_path = args.output_prefix.with_name(args.output_prefix.name + "_config.json")
    plot_path = args.output_prefix.with_suffix(".png")
    np.savez_compressed(
        archive_path,
        traces=traces,
        median=median,
        mad=mad,
        masks=masks,
        resampled=resampled,
        sample_indices=sample_indices,
        labels=labels,
        sample_batches=sample_batches,
        batch_seeds=np.array(batch_seeds, dtype=np.int64),
        times=times,
        feature_names=np.array(FEATURE_NAMES),
    )
    config = {
        "data": {
            "dataset": "MNIST",
            "torchvision_train": False,
            "role": "held-out ID validation reference",
            "num_samples": args.num_samples,
            "sample_indices": sample_indices.tolist(),
            "selection_seed": args.selection_seed,
            "normalisation": "[-1, 1]",
            "quantize_bins": cfg["training"]["quantize_bins"],
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": file_sha256(checkpoint_path),
            "model_type": "EMA",
            "config_path": args.config,
            "config_sha256": file_sha256(Path(args.config)),
        },
        "mask": {
            "type": "checkerboard",
            "num_blocks": num_blocks,
            "dimensions": dimensions,
            "shared_across_samples": True,
            "storage_shape": list(masks.shape),
            "encoding": "1=hidden, 0=observed",
        },
        "smc": {
            "num_steps": args.num_steps,
            "num_particles": args.num_particles,
            "sigma_1": cfg["training"]["sigma_1"],
            "eta": 1e-4,
            "weight_temp": 1.0,
            "dtype": "float32",
            "device": str(device),
            "batch_size": args.batch_size,
            "resampling": "multinomial with replacement",
            "resampling_schedule": "every step",
            "adaptive_resampling": False,
            "trace_collection": "before resampling",
        },
        "seeds": {
            "selection": args.selection_seed,
            "smc_base": args.smc_base_seed,
            "batch_rule": "smc_base + batch_index",
            "batch_seeds": batch_seeds,
            "torch_cpu_and_cuda_manual_seeds_set": True,
        },
        "arrays": {
            "traces": ["sample", "timestep", "feature"],
            "feature_names": FEATURE_NAMES,
            "median_and_mad": ["timestep", "feature"],
            "mad": "median absolute deviation without a scaling factor",
            "masks": ["sample", "flattened latent coordinate"],
            "times": "update index / num_steps for updates 1 through num_steps - 1",
        },
    }
    with config_path.open("w") as handle:
        json.dump(config, handle, indent=2)
    plot_reference(
        times,
        median,
        q25,
        q75,
        resampling_frequency,
        plot_path,
        args.num_samples,
        args.num_particles,
    )
    print(f"Saved {archive_path}")
    print(f"Saved {config_path}")
    print(f"Saved {plot_path}")
    print(f"MAD zero fraction per feature: {(mad == 0).mean(axis=0).tolist()}")


if __name__ == "__main__":
    main()

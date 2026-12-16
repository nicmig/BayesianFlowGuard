import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
import torch as th

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

from evaluate_smc_robustness import (
    FEATURE_NAMES,
    OOD_DATASETS,
    SPLITS,
    build_mask,
    collect_run,
    configuration_registry,
    finalize_run,
    run_directory,
    select_split_indices,
    set_local_seed,
    validate_split,
)
from evaluate_smc_robustness import load_archive
from report_smc_robustness import (
    aggregate_metrics,
    cross_seed_metrics,
    discover_runs,
    evaluate_gate,
    flatten_metrics,
    score_stability,
)
from torch_bfn.ood.robustness import bootstrap_auroc_ci, robustness_gate
from torch_bfn.ood.simple import simple_smc_scores


class RobustnessStatisticsTests(unittest.TestCase):
    def test_bootstrap_is_reproducible_and_perfect_separation_has_unit_interval(self):
        first = bootstrap_auroc_ci(
            np.array([0.0, 0.1, 0.2]), np.array([0.8, 0.9, 1.0]), n_bootstrap=50, seed=17
        )
        second = bootstrap_auroc_ci(
            np.array([0.0, 0.1, 0.2]), np.array([0.8, 0.9, 1.0]), n_bootstrap=50, seed=17
        )
        self.assertEqual(first, second)
        self.assertEqual(first, (1.0, 1.0))

    def test_bootstrap_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            bootstrap_auroc_ci(np.array([]), np.array([1.0]))
        with self.assertRaises(ValueError):
            bootstrap_auroc_ci(np.array([[0.0]]), np.array([1.0]))
        with self.assertRaises(ValueError):
            bootstrap_auroc_ci(np.array([0.0]), np.array([1.0]), n_bootstrap=0)
        with self.assertRaises(ValueError):
            bootstrap_auroc_ci(np.array([0.0]), np.array([1.0]), confidence=1.0)

    def test_gate_accepts_stable_results(self):
        gate = robustness_gate([0.91, 0.89], [0.48, 0.53], [0.75, 0.82], [0.8, 0.85])
        self.assertTrue(gate["passed"])
        self.assertAlmostEqual(gate["primary_mean_auroc"], 0.9)

    def test_gate_rejects_each_failure_mode(self):
        stable = ([0.91, 0.89], [0.48, 0.53], [0.75, 0.82], [0.8, 0.85])
        for position, values in (
            (0, [0.7, 0.72]),
            (0, [1.0, 1.0, 0.5]),
            (1, [0.5, 0.61]),
            (2, [0.9, 0.5]),
            (3, [0.9, 0.5]),
        ):
            arguments = list(stable)
            arguments[position] = values
            self.assertFalse(robustness_gate(*arguments)["passed"])
        with self.assertRaises(ValueError):
            robustness_gate([], [0.5], [0.8], [0.8])


class RobustnessManifestTests(unittest.TestCase):
    def test_registry_has_unique_expected_configurations(self):
        registry = configuration_registry()
        self.assertEqual(len(registry), 13)
        self.assertEqual(registry["primary"]["num_particles"], 100)
        self.assertEqual(registry["primary"]["num_blocks"], 7)
        self.assertEqual(registry["resampling_systematic"]["resampling_method"], "systematic")
        self.assertEqual(registry["resampling_stratified"]["resampling_method"], "stratified")
        self.assertEqual(set(registry), set(registry[key]["config_id"] for key in registry))

    def test_split_selection_is_deterministic_disjoint_and_shared_for_ood(self):
        datasets_by_name = {name: list(range(100)) for name in ("mnist", "kmnist", "fashionmnist")}
        first = select_split_indices(datasets_by_name, 10, 3)
        second = select_split_indices(datasets_by_name, 10, 3)
        for split_name in SPLITS:
            self.assertEqual(len(first[split_name]), 10)
            np.testing.assert_array_equal(first[split_name], second[split_name])
        id_sets = [set(first[name]) for name in ("id_reference", "id_calibration", "id_test")]
        self.assertEqual(set.intersection(*id_sets), set())
        np.testing.assert_array_equal(first["kmnist"], first["fashionmnist"])
        different = select_split_indices(datasets_by_name, 10, 4)
        self.assertFalse(np.array_equal(first["id_test"], different["id_test"]))

    def test_shifted_masks_have_expected_values_and_distinct_realisations(self):
        device = th.device("cpu")
        primary = build_mask((1, 28, 28), 7, [0, 0], device)
        shifted = build_mask((1, 28, 28), 7, [2, 0], device)
        self.assertEqual(primary.shape, (1, 784))
        self.assertEqual(set(th.unique(primary).tolist()), {0.0, 1.0})
        th.testing.assert_close(shifted, th.roll(primary.reshape(1, 1, 28, 28), (2, 0), (2, 3)).flatten(1))
        self.assertFalse(th.equal(primary, shifted))

    def test_local_cpu_seed_reproduces_random_values(self):
        set_local_seed(123, th.device("cpu"))
        first = th.rand(4)
        set_local_seed(123, th.device("cpu"))
        second = th.rand(4)
        th.testing.assert_close(first, second)

    def test_validate_split_rejects_manifest_mismatches(self):
        run_config = {
            "data": {"sample_indices": {"id_test": [1, 2]}},
            "smc": {"num_steps": 3},
            "mask": {"sha256": "expected"},
        }
        data = {
            "sample_indices": np.array([1, 2]),
            "feature_names": np.array(FEATURE_NAMES),
            "traces": np.zeros((2, 2, 4)),
            "mask": np.zeros(784, dtype=np.uint8),
        }
        with mock.patch("evaluate_smc_robustness.hashlib.sha256") as digest:
            digest.return_value.hexdigest.return_value = "expected"
            validate_split("id_test", data, run_config)
        for key, value in (
            ("sample_indices", np.array([1, 3])),
            ("feature_names", np.array(tuple(reversed(FEATURE_NAMES)))),
            ("traces", np.zeros((2, 3, 4))),
        ):
            invalid = {**data, key: value}
            with self.assertRaises(ValueError):
                validate_split("id_test", invalid, run_config)
        with self.assertRaises(ValueError):
            validate_split("id_test", data, run_config)

    def test_collect_refuses_an_existing_different_run_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "model.pt"
            checkpoint.write_bytes(b"checkpoint")
            config_path = root / "config.yaml"
            config_path.write_text("model: test\n")
            args = SimpleNamespace(
                config=str(config_path),
                root_dir=root,
                num_samples=2,
                num_steps=3,
                batch_size=1,
                smc_base_seed=20263000,
                calibration_quantile=0.95,
                epsilon=1e-8,
                device="cpu",
            )
            model_config = {
                "training": {"quantize_bins": 256, "sigma_1": 0.001},
                "inpainting": {"dimensions": [1, 28, 28]},
            }
            datasets_by_name = {name: list(range(20)) for name in ("mnist", "kmnist", "fashionmnist")}
            resources = (th.device("cpu"), None, model_config, checkpoint, datasets_by_name)
            run_dir = run_directory(root, 0, "primary", 0)
            run_dir.mkdir(parents=True)
            (run_dir / "run_config.json").write_text('{"different": true}')
            with self.assertRaisesRegex(ValueError, "Existing configuration differs"):
                collect_run(args, "primary", 0, 0, resources=resources)


def create_synthetic_run(root, inference_seed, offset=0.0):
    run_dir = run_directory(root, 0, "primary", inference_seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(100 + inference_seed)
    num_samples, num_steps = 4, 3
    mask = np.tile(np.arange(784) % 2, 1).astype(np.uint8)
    mask_hash = hashlib.sha256(mask.tobytes()).hexdigest()
    indices = {
        split_name: np.arange(num_samples, dtype=np.int64) + 100 * split_index
        for split_index, split_name in enumerate(SPLITS)
    }
    run_config = {
        "experiment": configuration_registry()["primary"],
        "selection_replicate": 0,
        "inference_seed": inference_seed,
        "data": {
            "num_samples_per_split": num_samples,
            "sample_indices": {name: values.tolist() for name, values in indices.items()},
        },
        "mask": {"sha256": mask_hash},
        "smc": {"num_steps": num_steps},
        "scoring": {"epsilon": 1e-8, "max_deviation": 5.0, "calibration_quantile": 0.95},
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config))
    for split_name in SPLITS:
        shift = 2.0 if split_name in OOD_DATASETS else 0.0
        traces = rng.normal(offset + shift, 0.1, size=(num_samples, num_steps - 1, 4)).astype(np.float32)
        reconstruction = np.full(num_samples, float(split_name in OOD_DATASETS), dtype=np.float32)
        np.savez_compressed(
            run_dir / f"{split_name}.npz",
            traces=traces,
            resampled=np.ones((num_samples, num_steps - 1), dtype=bool),
            reconstruction_mse=reconstruction,
            total_log_evidence=traces[:, :, 0].sum(axis=1),
            sample_indices=indices[split_name],
            labels=np.zeros(num_samples, dtype=np.int64),
            mask=mask,
            sample_batches=np.zeros(num_samples, dtype=np.int64),
            batch_seeds=np.array([inference_seed], dtype=np.int64),
            times=np.arange(1, num_steps, dtype=np.float32) / num_steps,
            feature_names=np.array(FEATURE_NAMES),
            runtime_seconds=np.float64(1.0),
            peak_memory_bytes=np.int64(100),
        )
    return run_dir, finalize_run(run_dir)


class RobustnessFinalizationTests(unittest.TestCase):
    def test_reference_and_calibration_use_id_only(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir, summary = create_synthetic_run(Path(directory), 0)
            reference = load_archive(run_dir / "reference_statistics.npz")
            raw_reference = load_archive(run_dir / "id_reference.npz")["traces"].astype(np.float64)
            np.testing.assert_allclose(reference["median"], np.median(raw_reference, axis=0))
            calibration = load_archive(run_dir / "id_calibration.npz")
            _, calibration_scores = simple_smc_scores(
                calibration["traces"], reference["median"], reference["mad"],
                epsilon=1e-8, max_deviation=5.0,
                reconstruction_mse=calibration["reconstruction_mse"],
            )
            for score_name, threshold in summary["calibration"]["thresholds"].items():
                self.assertAlmostEqual(threshold, float(np.quantile(calibration_scores[score_name], 0.95)))
            original_thresholds = summary["calibration"]["thresholds"].copy()
            for ood_name in OOD_DATASETS:
                data = load_archive(run_dir / f"{ood_name}.npz")
                data["traces"] += 100.0
                np.savez_compressed(run_dir / f"{ood_name}.npz", **data)
            repeated = finalize_run(run_dir)
            self.assertEqual(repeated["calibration"]["thresholds"], original_thresholds)

    def test_multi_seed_aggregation_cross_reference_and_stability(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            create_synthetic_run(root, 0)
            create_synthetic_run(root, 1)
            runs = discover_runs(root)
            self.assertEqual(len(runs), 2)
            metric_rows, control_rows = flatten_metrics(runs)
            aggregated = aggregate_metrics(metric_rows)
            self.assertEqual(len(aggregated), 14)
            self.assertTrue(all(row["n_runs"] == 2 for row in aggregated))
            cross_rows = cross_seed_metrics(runs)
            self.assertEqual(len(cross_rows), 28)
            self.assertEqual({row["reference_seed"] for row in cross_rows}, {0, 1})
            self.assertTrue(all(row["reference_seed"] != row["target_seed"] for row in cross_rows))
            rank_rows, variability_rows = score_stability(runs)
            self.assertEqual(len(rank_rows), 21)
            self.assertEqual(len(variability_rows), 21)
            self.assertTrue(all(row["n_seeds"] == 2 for row in rank_rows))
            gate = evaluate_gate(metric_rows, control_rows, cross_rows)
            self.assertNotEqual(gate.get("status"), "incomplete: multiple inference seeds are required")

    def test_gate_is_incomplete_without_cross_seed_results(self):
        with tempfile.TemporaryDirectory() as directory:
            create_synthetic_run(Path(directory), 0)
            runs = discover_runs(Path(directory))
            metric_rows, control_rows = flatten_metrics(runs)
            gate = evaluate_gate(metric_rows, control_rows, [])
            self.assertFalse(gate["passed"])
            self.assertEqual(gate["status"], "incomplete: multiple inference seeds are required")


if __name__ == "__main__":
    unittest.main()

import math
import unittest
from unittest import mock

import torch as th

from torch_bfn.speed_inpainting import (
    _effective_sample_size,
    _resampling_indices,
    _weight_entropy,
    _weighted_particle_variance,
    smc_inpaint,
)


class ZeroModel(th.nn.Module):
    def forward(self, x, t):
        return th.zeros_like(x)


class DiagnosticFormulaTests(unittest.TestCase):
    def test_equal_weights_give_full_ess_and_maximum_entropy(self):
        logits = th.zeros((8, 2))
        probs = logits.softmax(dim=0)
        log_probs = logits.log_softmax(dim=0)

        ess = _effective_sample_size(probs)
        entropy = _weight_entropy(probs, log_probs)

        th.testing.assert_close(ess, th.full((2,), 8.0))
        th.testing.assert_close(ess / 8, th.ones((2,)))
        th.testing.assert_close(entropy, th.full((2,), math.log(8)))

    def test_dominant_weight_give_unit_ess_and_zero_entropy(self):
        logits = th.tensor([[40.0], [0.0], [0.0], [0.0]])
        probs = logits.softmax(dim=0)
        log_probs = logits.log_softmax(dim=0)

        ess = _effective_sample_size(probs)
        entropy = _weight_entropy(probs, log_probs)

        th.testing.assert_close(ess, th.ones((1,)), rtol=0, atol=1e-6)
        th.testing.assert_close(ess / 4, th.full((1,), 0.25), rtol=0, atol=1e-6)
        th.testing.assert_close(entropy, th.zeros((1,)), rtol=0, atol=1e-6)

    def test_entropy_is_bounded(self):
        generator = th.Generator().manual_seed(11)
        logits = th.randn((7, 3), generator=generator)
        probs = logits.softmax(dim=0)
        entropy = _weight_entropy(probs, logits.log_softmax(dim=0))

        self.assertTrue(th.all(entropy >= 0))
        self.assertTrue(th.all(entropy <= math.log(7)))

    def test_weighted_particle_variance(self):
        particles = th.tensor([[[1.0, 2.0]], [[3.0, 4.0]], [[5.0, 8.0]]])
        probs = th.tensor([[0.2], [0.3], [0.5]])

        variance = _weighted_particle_variance(particles, probs)

        th.testing.assert_close(variance, th.tensor([4.34]))
        self.assertTrue(th.all(variance >= 0))


class ResamplingTests(unittest.TestCase):
    def test_non_greedy_indices_have_expected_shape_and_reproduce(self):
        generator = th.Generator().manual_seed(7)
        probs = th.softmax(th.randn((8, 3), generator=generator), dim=0)
        for method in ("multinomial", "systematic", "stratified"):
            with self.subTest(method=method):
                th.manual_seed(19)
                first = _resampling_indices(probs, method)
                th.manual_seed(19)
                second = _resampling_indices(probs, method)
                self.assertEqual(first.shape, (8, 3))
                self.assertTrue(th.all(first >= 0))
                self.assertTrue(th.all(first < 8))
                th.testing.assert_close(first, second, rtol=0, atol=0)

    def test_dominant_weight_selects_its_ancestor_for_every_method(self):
        probs = th.zeros((4, 2))
        probs[2] = 1.0
        for method in ("multinomial", "systematic", "stratified"):
            with self.subTest(method=method):
                indices = _resampling_indices(probs, method)
                th.testing.assert_close(indices, th.full((4, 2), 2))

    def test_invalid_method_is_rejected(self):
        with self.assertRaises(ValueError):
            _resampling_indices(th.full((4, 1), 0.25), "top_weight")


class SMCTraceTests(unittest.TestCase):
    def setUp(self):
        self.model = ZeroModel()
        self.x = th.tensor([
            [0.2, -0.4, 0.6, -0.8],
            [-0.1, 0.3, -0.5, 0.7],
        ])
        self.mask = th.tensor([
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0],
        ])
        self.kwargs = {
            "num_steps": 4,
            "num_particles": 5,
            "device_str": "cpu",
            "record_particles": True,
        }

    def run_smc(self, **overrides):
        kwargs = {**self.kwargs, **overrides}
        return smc_inpaint(self.model, self.x, self.mask, **kwargs)

    def test_diagnostics_are_captured_before_resampling(self):
        captured_probs = []
        captured_particles = []
        original_multinomial = th.multinomial
        original_gather = th.gather

        def capture_multinomial(probs, *args, **kwargs):
            captured_probs.append(probs.detach().clone())
            return original_multinomial(probs, *args, **kwargs)

        def capture_gather(particles, *args, **kwargs):
            captured_particles.append(particles.detach().clone())
            return original_gather(particles, *args, **kwargs)

        th.manual_seed(17)
        with mock.patch.object(th, "multinomial", side_effect=capture_multinomial), \
                mock.patch.object(th, "gather", side_effect=capture_gather):
            result = self.run_smc(collect_trace=True)

        self.assertEqual(len(captured_probs), 3)
        self.assertEqual(len(captured_particles), 3)
        for field in (
            result.trace.incremental_log_evidence,
            result.trace.ess_normalised,
            result.trace.weight_entropy,
            result.trace.particle_variance,
            result.trace.resampled,
        ):
            self.assertEqual(field.shape, (3, 2))

        for step, (batch_probs, particles) in enumerate(zip(captured_probs, captured_particles)):
            probs = batch_probs.T
            mean = (probs.unsqueeze(-1) * particles).sum(dim=0)
            coordinate_variance = (
                probs.unsqueeze(-1) * (particles - mean.unsqueeze(0)).square()
            ).sum(dim=0)
            expected_ess = 1.0 / (5 * probs.square().sum(dim=0))
            expected_entropy = -(probs * probs.log()).sum(dim=0)

            th.testing.assert_close(result.trace.ess_normalised[step], expected_ess)
            th.testing.assert_close(result.trace.weight_entropy[step], expected_entropy)
            th.testing.assert_close(
                result.trace.particle_variance[step], coordinate_variance.mean(dim=-1)
            )

        self.assertTrue(result.trace.resampled.all())

    def test_multinomial_resampling_never_calls_greedy_selection(self):
        original_multinomial = th.multinomial
        with mock.patch.object(th, "argmax", side_effect=AssertionError("argmax called")), \
                mock.patch.object(th, "topk", side_effect=AssertionError("topk called")), \
                mock.patch.object(th, "multinomial", wraps=original_multinomial) as multinomial:
            th.manual_seed(23)
            result = self.run_smc(collect_trace=True)

        self.assertEqual(multinomial.call_count, 3)
        self.assertTrue(result.trace.resampled.all())

    def test_systematic_and_stratified_smc_never_call_greedy_selection(self):
        for method in ("systematic", "stratified"):
            with self.subTest(method=method):
                with mock.patch.object(th, "argmax", side_effect=AssertionError("argmax called")), \
                        mock.patch.object(th, "topk", side_effect=AssertionError("topk called")):
                    th.manual_seed(23)
                    result = self.run_smc(collect_trace=True, resampling_method=method)
                self.assertTrue(result.trace.resampled.all())

    def test_default_resampling_matches_explicit_multinomial(self):
        th.manual_seed(27)
        default = self.run_smc(collect_trace=True)
        th.manual_seed(27)
        multinomial = self.run_smc(collect_trace=True, resampling_method="multinomial")

        th.testing.assert_close(default.sample, multinomial.sample, rtol=0, atol=0)
        th.testing.assert_close(default.log_evidence, multinomial.log_evidence, rtol=0, atol=0)

    def test_incremental_evidence_sums_to_total_evidence(self):
        th.manual_seed(29)
        result = self.run_smc(collect_trace=True)

        th.testing.assert_close(result.trace.incremental_log_evidence, result.step_log_weights)
        th.testing.assert_close(
            result.trace.incremental_log_evidence.sum(dim=0),
            result.log_evidence,
            rtol=0,
            atol=0,
        )

    def test_reconstruction_loss_is_final_hidden_region_mse(self):
        th.manual_seed(37)
        result = self.run_smc(collect_trace=True)

        hidden_counts = self.mask.sum(dim=1)
        expected = (self.mask * (result.sample - self.x).square()).sum(dim=1) / hidden_counts
        th.testing.assert_close(result.reconstruction_loss, expected)
        self.assertTrue(th.all(result.reconstruction_loss >= 0))

    def test_tracing_preserves_seeded_outputs(self):
        th.manual_seed(31)
        without_trace = self.run_smc(collect_trace=False)
        th.manual_seed(31)
        with_trace = self.run_smc(collect_trace=True)

        self.assertIsNone(without_trace.trace)
        self.assertIsNotNone(with_trace.trace)
        for field in (
            "sample",
            "energy",
            "log_evidence",
            "reconstruction_loss",
            "step_log_weights",
            "ess",
            "particle_history",
        ):
            with self.subTest(field=field):
                th.testing.assert_close(
                    getattr(with_trace, field),
                    getattr(without_trace, field),
                    rtol=0,
                    atol=0,
                )


if __name__ == "__main__":
    unittest.main()

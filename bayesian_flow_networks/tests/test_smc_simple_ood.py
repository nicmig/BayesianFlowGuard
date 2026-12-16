import unittest

import numpy as np

from torch_bfn.ood.simple import (
    COMBINED_SCORE,
    FEATURE_NAMES,
    LOG_EVIDENCE_BASELINE,
    RECONSTRUCTION_BASELINE,
    simple_smc_scores,
)


class SimpleSMCScoreTests(unittest.TestCase):
    def test_feature_and_combined_scores_average_clipped_deviations(self):
        traces = np.array([[[1.4826, -1.4826, 0.0, 0.0], [14.826, 0.0, 0.0, 0.0]]])
        median = np.zeros((2, 4))
        mad = np.ones((2, 4))

        deviations, scores = simple_smc_scores(traces, median, mad, epsilon=0.0)

        np.testing.assert_allclose(deviations, [[[1.0, 1.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]]])
        np.testing.assert_allclose(scores[FEATURE_NAMES[0]], [3.0])
        np.testing.assert_allclose(scores[FEATURE_NAMES[1]], [0.5])
        np.testing.assert_allclose(scores[COMBINED_SCORE], [0.875])
        np.testing.assert_allclose(scores[LOG_EVIDENCE_BASELINE], [-16.3086])

    def test_zero_mad_uses_epsilon_and_clipping(self):
        traces = np.array([[[0.0, 0.0, 0.0, 0.0], [10.0, 0.0, 0.0, 0.0]]])
        median = np.zeros((2, 4))
        mad = np.zeros((2, 4))

        deviations, scores = simple_smc_scores(
            traces, median, mad, epsilon=1e-3, max_deviation=5.0
        )

        np.testing.assert_array_equal(deviations, [[[0.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]]])
        np.testing.assert_array_equal(scores[COMBINED_SCORE], [0.625])

    def test_reconstruction_mse_is_a_direct_baseline(self):
        traces = np.zeros((2, 3, 4))
        median = np.zeros((3, 4))
        mad = np.ones((3, 4))
        reconstruction_mse = np.array([0.25, 1.5])

        _, scores = simple_smc_scores(
            traces, median, mad, reconstruction_mse=reconstruction_mse
        )

        np.testing.assert_array_equal(scores[RECONSTRUCTION_BASELINE], reconstruction_mse)
        with self.assertRaises(ValueError):
            simple_smc_scores(
                traces, median, mad, reconstruction_mse=np.array([0.25])
            )

    def test_reference_shapes_are_validated(self):
        with self.assertRaises(ValueError):
            simple_smc_scores(np.zeros((2, 3, 4)), np.zeros((3, 4)), np.zeros((2, 4)))


if __name__ == "__main__":
    unittest.main()

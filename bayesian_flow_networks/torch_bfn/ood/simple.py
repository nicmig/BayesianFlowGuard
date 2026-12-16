from typing import Dict, Tuple

import numpy as np


FEATURE_NAMES = (
    "incremental_log_evidence",
    "ess_normalised",
    "weight_entropy",
    "particle_variance",
)
COMBINED_SCORE = "combined"
LOG_EVIDENCE_BASELINE = "negative_total_log_evidence"
RECONSTRUCTION_BASELINE = "final_reconstruction_mse"


def simple_smc_scores(
    traces: np.ndarray,
    id_median: np.ndarray,
    id_mad: np.ndarray,
    epsilon: float = 1e-8,
    max_deviation: float = 5.0,
    reconstruction_mse: np.ndarray = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Score traces against an ID-only reference; higher scores mean more OOD."""
    if traces.ndim != 3 or traces.shape[2] != len(FEATURE_NAMES):
        raise ValueError("traces must have shape (samples, timesteps, 4).")
    expected_shape = traces.shape[1:]
    if id_median.shape != expected_shape or id_mad.shape != expected_shape:
        raise ValueError("ID median and MAD must have shape (timesteps, 4).")
    if epsilon < 0 or max_deviation <= 0:
        raise ValueError("epsilon must be nonnegative and max_deviation must be positive.")

    values = traces.astype(np.float64)
    median = id_median.astype(np.float64)
    mad = id_mad.astype(np.float64)
    deviations = np.abs((values - median[None]) / (1.4826 * mad[None] + epsilon))
    deviations = np.minimum(deviations, max_deviation)
    feature_scores = deviations.mean(axis=1)
    scores = {name: feature_scores[:, index] for index, name in enumerate(FEATURE_NAMES)}
    scores[COMBINED_SCORE] = deviations.mean(axis=(1, 2))
    scores[LOG_EVIDENCE_BASELINE] = -values[:, :, 0].sum(axis=1)
    if reconstruction_mse is not None:
        reconstruction_mse = np.asarray(reconstruction_mse, dtype=np.float64)
        if reconstruction_mse.shape != (traces.shape[0],):
            raise ValueError("reconstruction_mse must have shape (samples,).")
        scores[RECONSTRUCTION_BASELINE] = reconstruction_mse
    return deviations, scores

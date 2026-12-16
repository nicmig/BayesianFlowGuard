from typing import Sequence

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_auroc_ci(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 20264000,
    confidence: float = 0.95,
):
    id_scores = np.asarray(id_scores, dtype=np.float64)
    ood_scores = np.asarray(ood_scores, dtype=np.float64)
    if id_scores.ndim != 1 or ood_scores.ndim != 1 or not len(id_scores) or not len(ood_scores):
        raise ValueError("ID and OOD scores must be nonempty one-dimensional arrays.")
    if n_bootstrap < 1 or not 0 < confidence < 1:
        raise ValueError("Bootstrap count must be positive and confidence must be in (0, 1).")
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        id_sample = rng.choice(id_scores, size=len(id_scores), replace=True)
        ood_sample = rng.choice(ood_scores, size=len(ood_scores), replace=True)
        labels = np.concatenate([
            np.zeros(len(id_sample), dtype=np.int64),
            np.ones(len(ood_sample), dtype=np.int64),
        ])
        estimates[index] = roc_auc_score(
            labels, np.concatenate([id_sample, ood_sample])
        )
    alpha = (1.0 - confidence) / 2.0
    return tuple(np.quantile(estimates, [alpha, 1.0 - alpha]).tolist())


def robustness_gate(
    primary_aurocs: Sequence[float],
    id_control_aurocs: Sequence[float],
    factor_aurocs: Sequence[float],
    cross_seed_aurocs: Sequence[float],
    minimum_primary_mean: float = 0.8,
    maximum_id_control_deviation: float = 0.1,
):
    groups = (primary_aurocs, id_control_aurocs, factor_aurocs, cross_seed_aurocs)
    if any(not len(values) for values in groups):
        raise ValueError("Every robustness-gate input must be nonempty.")
    primary_mean = float(np.mean(primary_aurocs))
    primary_min = float(np.min(primary_aurocs))
    id_control_max_deviation = float(
        np.max(np.abs(np.asarray(id_control_aurocs) - 0.5))
    )
    factor_min = float(np.min(factor_aurocs))
    cross_seed_min = float(np.min(cross_seed_aurocs))
    return {
        "primary_mean_auroc": primary_mean,
        "primary_min_auroc": primary_min,
        "id_control_max_absolute_deviation_from_chance": id_control_max_deviation,
        "factor_min_auroc": factor_min,
        "cross_seed_min_auroc": cross_seed_min,
        "criteria": {
            "primary_mean_auroc_at_least": minimum_primary_mean,
            "every_primary_auroc_above_chance": True,
            "id_control_absolute_deviation_at_most": maximum_id_control_deviation,
            "every_reasonable_factor_auroc_above_chance": True,
            "every_cross_seed_auroc_above_chance": True,
        },
        "passed": bool(
            primary_mean >= minimum_primary_mean
            and primary_min > 0.5
            and id_control_max_deviation <= maximum_id_control_deviation
            and factor_min > 0.5
            and cross_seed_min > 0.5
        ),
    }

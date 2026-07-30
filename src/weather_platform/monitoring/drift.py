from __future__ import annotations

from dataclasses import dataclass
from math import log, sqrt

import numpy as np


@dataclass(frozen=True, slots=True)
class NumericalDrift:
    psi: float
    ks_statistic: float
    mean_shift: float
    standard_deviation_shift: float
    missing_ratio_shift: float


@dataclass(frozen=True, slots=True)
class CategoricalDrift:
    jensen_shannon_divergence: float
    maximum_class_share_change: float
    unknown_category_ratio: float


def numerical_drift(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    bins: int = 10,
) -> NumericalDrift:
    reference_values = np.asarray(reference, dtype=float).reshape(-1)
    current_values = np.asarray(current, dtype=float).reshape(-1)
    if not reference_values.size or not current_values.size or bins < 2:
        raise ValueError("Numerical drift requires non-empty arrays and at least two bins")
    reference_missing = float(np.isnan(reference_values).mean())
    current_missing = float(np.isnan(current_values).mean())
    reference_clean = reference_values[np.isfinite(reference_values)]
    current_clean = current_values[np.isfinite(current_values)]
    if not reference_clean.size or not current_clean.size:
        raise ValueError("Numerical drift requires finite observations")
    edges = np.unique(np.quantile(reference_clean, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        edges = np.asarray([-np.inf, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    reference_hist = np.histogram(reference_clean, bins=edges)[0].astype(float)
    current_hist = np.histogram(current_clean, bins=edges)[0].astype(float)
    reference_share = _smoothed_share(reference_hist)
    current_share = _smoothed_share(current_hist)
    psi = float(np.sum((current_share - reference_share) * np.log(current_share / reference_share)))
    combined = np.sort(np.unique(np.concatenate([reference_clean, current_clean])))
    reference_cdf = np.searchsorted(
        np.sort(reference_clean),
        combined,
        side="right",
    ) / len(reference_clean)
    current_cdf = np.searchsorted(
        np.sort(current_clean),
        combined,
        side="right",
    ) / len(current_clean)
    reference_std = float(np.std(reference_clean))
    denominator = reference_std if reference_std > 1e-12 else 1.0
    return NumericalDrift(
        psi=psi,
        ks_statistic=float(np.max(np.abs(reference_cdf - current_cdf))),
        mean_shift=float(abs(np.mean(current_clean) - np.mean(reference_clean)) / denominator),
        standard_deviation_shift=float(abs(np.std(current_clean) - reference_std) / denominator),
        missing_ratio_shift=current_missing - reference_missing,
    )


def categorical_drift(
    reference: np.ndarray,
    current: np.ndarray,
    *,
    known_categories: tuple[str, ...],
) -> CategoricalDrift:
    reference_values = np.asarray(reference, dtype=str).reshape(-1)
    current_values = np.asarray(current, dtype=str).reshape(-1)
    if not reference_values.size or not current_values.size:
        raise ValueError("Categorical drift requires non-empty arrays")
    categories = tuple(sorted(set(known_categories) | set(reference_values) | set(current_values)))
    reference_share = _category_shares(reference_values, categories)
    current_share = _category_shares(current_values, categories)
    midpoint = (reference_share + current_share) / 2
    divergence = (
        _kl_divergence(reference_share, midpoint) + _kl_divergence(current_share, midpoint)
    ) / 2
    known = set(known_categories)
    unknown_ratio = sum(value not in known for value in current_values) / len(current_values)
    return CategoricalDrift(
        jensen_shannon_divergence=float(sqrt(max(0.0, divergence))),
        maximum_class_share_change=float(np.max(np.abs(current_share - reference_share))),
        unknown_category_ratio=float(unknown_ratio),
    )


def _smoothed_share(counts: np.ndarray) -> np.ndarray:
    epsilon = 1e-6
    adjusted = counts + epsilon
    result: np.ndarray = adjusted / adjusted.sum()
    return result


def _category_shares(values: np.ndarray, categories: tuple[str, ...]) -> np.ndarray:
    counts = np.asarray([np.sum(values == category) for category in categories], dtype=float)
    return _smoothed_share(counts)


def _kl_divergence(left: np.ndarray, right: np.ndarray) -> float:
    return float(sum(a * log(a / b) for a, b in zip(left, right, strict=True)))

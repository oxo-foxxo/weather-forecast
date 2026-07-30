from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class PairedComparison:
    mean_difference: float
    confidence_interval_low: float
    confidence_interval_high: float
    observation_count: int
    block_length: int
    samples: int


def moving_block_bootstrap(
    champion_losses: np.ndarray,
    challenger_losses: np.ndarray,
    *,
    block_length: int,
    samples: int,
    confidence_level: float,
    random_seed: int,
) -> PairedComparison:
    champion = np.asarray(champion_losses, dtype=float).reshape(-1)
    challenger = np.asarray(challenger_losses, dtype=float).reshape(-1)
    if champion.shape != challenger.shape or champion.size < 2:
        raise ValueError("Paired comparison requires equal non-trivial arrays")
    if not np.isfinite(champion).all() or not np.isfinite(challenger).all():
        raise ValueError("Paired comparison requires finite losses")
    if block_length < 1 or block_length > champion.size:
        raise ValueError("Block length exceeds the comparison interval")
    if samples < 20 or not 0.5 < confidence_level < 1:
        raise ValueError("Invalid bootstrap configuration")
    improvements = champion - challenger
    rng = np.random.default_rng(random_seed)
    block_starts = np.arange(champion.size - block_length + 1)
    blocks_needed = int(np.ceil(champion.size / block_length))
    means = np.empty(samples, dtype=float)
    for sample in range(samples):
        starts = rng.choice(block_starts, size=blocks_needed, replace=True)
        indexes = np.concatenate([np.arange(start, start + block_length) for start in starts])[
            : champion.size
        ]
        means[sample] = float(np.mean(improvements[indexes]))
    alpha = 1.0 - confidence_level
    return PairedComparison(
        mean_difference=float(np.mean(improvements)),
        confidence_interval_low=float(np.quantile(means, alpha / 2)),
        confidence_interval_high=float(np.quantile(means, 1 - alpha / 2)),
        observation_count=champion.size,
        block_length=block_length,
        samples=samples,
    )

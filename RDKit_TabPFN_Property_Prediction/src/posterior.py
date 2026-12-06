"""
Posterior summary and epistemic-uncertainty measures.

TabPFN returns a full predictive distribution per molecule. We summarise it as
a robust point estimate (posterior median) plus dispersion measures derived from
the posterior quantiles: the central 90% interval width and a quantile-based
standard deviation. These are the raw, model-native uncertainty signals that the
conformal stage later calibrates and that the screening/feedback stage consumes.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class PosteriorResult:
    point: np.ndarray          # posterior median (robust point estimate)
    mean: np.ndarray
    quantiles: np.ndarray      # [n, q]
    levels: list[float]

    def q(self, level: float) -> np.ndarray:
        idx = int(np.argmin([abs(lv - level) for lv in self.levels]))
        return self.quantiles[:, idx]

    def interval_width(self, central: float = 0.90) -> np.ndarray:
        lo = (1 - central) / 2
        hi = 1 - lo
        return self.q(hi) - self.q(lo)

    def native_std(self) -> np.ndarray:
        """Quantile-based standard deviation (symmetric 90% interval)."""
        width = self.interval_width(0.90)
        return width / (2 * 1.28155)

    @classmethod
    def from_outputs(cls, out: dict) -> "PosteriorResult":
        return cls(
            point=out["median"].astype(float),
            mean=out["mean"].astype(float),
            quantiles=np.asarray(out["quantiles"], dtype=float),
            levels=list(out["quantile_levels"]),
        )


def coverage_stats(y_true, lo, hi):
    """Empirical coverage and mean interval width for a candidate band."""
    inside = (y_true >= lo) & (y_true <= hi)
    return {
        "picp": float(np.mean(inside)),
        "mpiw": float(np.mean(hi - lo)),
        "n": int(len(y_true)),
    }

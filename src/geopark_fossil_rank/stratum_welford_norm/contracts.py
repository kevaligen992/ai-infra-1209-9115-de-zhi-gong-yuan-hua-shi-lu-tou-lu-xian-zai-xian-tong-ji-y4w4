"""Data contracts for Welford online terrain feature standardization."""

from __future__ import annotations

from dataclasses import dataclass, field


TERRAIN_FEATURE_KEYS: tuple[str, ...] = (
    "slope_dip_deg",
    "cliff_moisture_pct",
    "trail_elevation_m",
    "scree_index",
)


class StratumNormError(ValueError):
    """Raised when terrain feature normalization receives invalid inputs or unfitted state."""


@dataclass(frozen=True)
class TerrainFeatureFrame:
    """Raw terrain measurements associated with a candidate outcrop stop."""

    stop_id: str
    slope_dip_deg: float
    cliff_moisture_pct: float
    trail_elevation_m: float
    scree_index: float

    def as_vector(self) -> tuple[float, float, float, float]:
        """Return ordered feature tuple matching TERRAIN_FEATURE_KEYS."""
        return (
            self.slope_dip_deg,
            self.cliff_moisture_pct,
            self.trail_elevation_m,
            self.scree_index,
        )

    def as_dict(self) -> dict[str, float]:
        """Return keyed mapping of terrain feature values."""
        return {
            "slope_dip_deg": self.slope_dip_deg,
            "cliff_moisture_pct": self.cliff_moisture_pct,
            "trail_elevation_m": self.trail_elevation_m,
            "scree_index": self.scree_index,
        }


@dataclass(frozen=True)
class WelfordRunningStats:
    """Immutable snapshot of single-pass Welford mean and variance state."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_eps: float
    eps: float
    is_constant: bool


@dataclass(frozen=True)
class StandardizedTerrainRow:
    """Standardized terrain z-scores and local sensitivity derivatives for one stop."""

    stop_id: str
    z_scores: dict[str, float]
    inv_std: dict[str, float]
    l2_norm: float
    clipped: bool = False


@dataclass(frozen=True)
class NormalizationDiagnostics:
    """Summary of Welford normalization stability and degenerate-feature handling."""

    sample_count: int
    eps: float
    zero_variance_features: tuple[str, ...]
    stats_by_feature: dict[str, WelfordRunningStats] = field(default_factory=dict)

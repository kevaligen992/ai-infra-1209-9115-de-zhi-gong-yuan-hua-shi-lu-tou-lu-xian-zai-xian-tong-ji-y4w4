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
    # Shift-invariant view: z minus the mean z of the request batch, per feature.
    # A common additive datum offset (e.g. a large elevation shift) cancels exactly,
    # so any risk logic built on these values is invariant to such an offset while
    # remaining batch-composition consistent because it derives from locked stats.
    centered_z_scores: dict[str, float] = field(default_factory=dict)
    centered_l2_norm: float = 0.0
    # Baseline-locked, datum-shift-invariant elevation percentile rank in (-0.5, 0.5].
    # Depends only on ordering within the frozen baseline, so a global elevation offset
    # and batch composition both leave it unchanged. 0.0 when no baseline is locked.
    elevation_percentile: float = 0.0


@dataclass(frozen=True)
class CompactStandardizedRow:
    """Memory-compact standardized row using fixed-order tuples instead of dicts.

    Designed for high-volume (100k+ observation) streams. Feature order always matches
    :data:`TERRAIN_FEATURE_KEYS`. Exposes lazy dict views so existing dict-based callers
    keep working without paying for eagerly allocated per-row dictionaries.
    """

    stop_id: str
    z_values: tuple[float, ...]
    inv_std_values: tuple[float, ...]
    l2_norm: float
    centered_values: tuple[float, ...] = ()
    centered_l2_norm: float = 0.0
    clipped: bool = False
    elevation_percentile: float = 0.0

    def _as_dict(self, values: tuple[float, ...]) -> dict[str, float]:
        return {key: values[idx] for idx, key in enumerate(TERRAIN_FEATURE_KEYS)}

    @property
    def z_scores(self) -> dict[str, float]:
        return self._as_dict(self.z_values)

    @property
    def inv_std(self) -> dict[str, float]:
        return self._as_dict(self.inv_std_values)

    @property
    def centered_z_scores(self) -> dict[str, float]:
        if not self.centered_values:
            return {}
        return self._as_dict(self.centered_values)


@dataclass(frozen=True)
class NormalizationDiagnostics:
    """Summary of Welford normalization stability and degenerate-feature handling."""

    sample_count: int
    eps: float
    zero_variance_features: tuple[str, ...]
    stats_by_feature: dict[str, WelfordRunningStats] = field(default_factory=dict)

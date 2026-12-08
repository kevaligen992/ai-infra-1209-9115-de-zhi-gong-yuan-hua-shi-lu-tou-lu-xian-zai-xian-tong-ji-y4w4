"""Numerically stable Welford single-pass standardization for stratum terrain features."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from .contracts import (
    TERRAIN_FEATURE_KEYS,
    NormalizationDiagnostics,
    StandardizedTerrainRow,
    StratumNormError,
    TerrainFeatureFrame,
    WelfordRunningStats,
)


class _WelfordAccumulator:
    """Mutable single-pass Welford state supporting streaming updates and parallel merge."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        self.feature_name = feature_name
        self.eps = eps
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise StratumNormError(f"Non-finite value for {self.feature_name}: {value!r}")
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def merge_from(self, other: _WelfordAccumulator) -> None:
        """Combine two Welford accumulators using Chan's parallel variance update."""
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean
            self.m2 = other.m2
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.mean = self.mean + delta * (other.count / total)
        self.m2 = self.m2 + other.m2 + (delta * delta) * (self.count * other.count / total)
        self.count = total

    def variance(self) -> float:
        if self.count <= 0:
            return 0.0
        raw_var = self.m2 / self.count
        return raw_var if raw_var > 0.0 else 0.0

    def std_with_eps(self) -> float:
        return math.sqrt(self.variance() + self.eps)

    def snapshot(self) -> WelfordRunningStats:
        var = self.variance()
        std_eps = math.sqrt(var + self.eps)
        return WelfordRunningStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=var,
            std_eps=std_eps,
            eps=self.eps,
            is_constant=var <= 1e-15,
        )


class StratumWelfordNormalizer:
    """Single-pass Welford normalizer immune to large constant offsets and zero-variance columns."""

    def __init__(
        self,
        eps: float = 1e-8,
        z_clip: float | None = 8.0,
        feature_keys: tuple[str, ...] = TERRAIN_FEATURE_KEYS,
    ) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise StratumNormError(f"eps must be positive and finite, got {eps!r}")
        if z_clip is not None and (z_clip <= 0.0 or not math.isfinite(z_clip)):
            raise StratumNormError(f"z_clip must be positive or None, got {z_clip!r}")
        self._eps = float(eps)
        self._z_clip = z_clip
        self._feature_keys = feature_keys
        self._accumulators: dict[str, _WelfordAccumulator] = {
            key: _WelfordAccumulator(key, eps=self._eps) for key in self._feature_keys
        }

    @property
    def is_fitted(self) -> bool:
        """Return whether at least one sample has been observed."""
        return all(acc.count > 0 for acc in self._accumulators.values())

    @property
    def sample_count(self) -> int:
        """Return total number of fitted terrain frames."""
        if not self._feature_keys:
            return 0
        return self._accumulators[self._feature_keys[0]].count

    def _extract_feature_map(
        self, row: TerrainFeatureFrame | Mapping[str, float]
    ) -> tuple[str, dict[str, float]]:
        if isinstance(row, TerrainFeatureFrame):
            return row.stop_id, row.as_dict()
        if isinstance(row, Mapping):
            stop_id = str(row.get("stop_id", "ROW")).strip() or "ROW"
            values: dict[str, float] = {}
            for key in self._feature_keys:
                if key not in row:
                    raise StratumNormError(f"Missing terrain feature {key!r} in row {stop_id!r}")
                val = float(row[key])
                if not math.isfinite(val):
                    raise StratumNormError(f"Non-finite terrain feature {key!r}={val!r}")
                values[key] = val
            return stop_id, values
        raise StratumNormError("Terrain row must be TerrainFeatureFrame or mapping.")

    def partial_fit(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> NormalizationDiagnostics:
        """Stream additional terrain rows into running Welford statistics."""
        if not rows:
            raise StratumNormError("Cannot fit Welford normalizer on an empty sequence.")
        for row in rows:
            _, fmap = self._extract_feature_map(row)
            for key in self._feature_keys:
                self._accumulators[key].update(fmap[key])
        return self.diagnostics()

    def fit(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> NormalizationDiagnostics:
        """Reset statistics and perform a single-pass Welford fit on all rows."""
        self._accumulators = {
            key: _WelfordAccumulator(key, eps=self._eps) for key in self._feature_keys
        }
        return self.partial_fit(rows)

    def merge(self, other: StratumWelfordNormalizer) -> NormalizationDiagnostics:
        """Merge statistics from another fitted normalizer with matching keys."""
        if other._feature_keys != self._feature_keys:
            raise StratumNormError("Cannot merge normalizers with mismatched feature_keys.")
        for key in self._feature_keys:
            self._accumulators[key].merge_from(other._accumulators[key])
        return self.diagnostics()

    def load_snapshot(self, stats_map: Mapping[str, Mapping[str, float]]) -> None:
        """Restore locked Welford statistics from serialized policy baseline."""
        for key in self._feature_keys:
            if key not in stats_map:
                raise StratumNormError(f"Missing baseline stats for feature {key!r}")
            entry = stats_map[key]
            acc = _WelfordAccumulator(key, eps=self._eps)
            acc.count = int(entry["count"])
            acc.mean = float(entry["mean"])
            acc.m2 = float(entry["m2"])
            if acc.count <= 0 or not (math.isfinite(acc.mean) and math.isfinite(acc.m2)):
                raise StratumNormError(f"Invalid baseline stats for feature {key!r}")
            self._accumulators[key] = acc

    def export_snapshot(self) -> dict[str, dict[str, float | int]]:
        """Export Welford running stats as plain JSON-serializable dicts."""
        return {
            key: {
                "count": acc.count,
                "mean": acc.mean,
                "m2": acc.m2,
                "variance": acc.variance(),
                "std_eps": acc.std_with_eps(),
            }
            for key, acc in self._accumulators.items()
        }

    def diagnostics(self) -> NormalizationDiagnostics:
        """Return immutable Welford running stats and constant-feature summary."""
        stats_by_feature = {key: acc.snapshot() for key, acc in self._accumulators.items()}
        zero_var = tuple(
            key for key, snap in stats_by_feature.items() if snap.is_constant
        )
        return NormalizationDiagnostics(
            sample_count=self.sample_count,
            eps=self._eps,
            zero_variance_features=zero_var,
            stats_by_feature=stats_by_feature,
        )

    def transform_one(
        self, row: TerrainFeatureFrame | Mapping[str, float]
    ) -> StandardizedTerrainRow:
        """Standardize a single terrain frame strictly using locked Welford statistics."""
        if not self.is_fitted:
            raise StratumNormError("StratumWelfordNormalizer must be fitted before transform.")
        stop_id, fmap = self._extract_feature_map(row)
        z_scores: dict[str, float] = {}
        inv_std: dict[str, float] = {}
        clipped = False
        sq_sum = 0.0

        for key in self._feature_keys:
            acc = self._accumulators[key]
            denom = acc.std_with_eps()
            inv = 1.0 / denom
            z_raw = (fmap[key] - acc.mean) * inv
            if not math.isfinite(z_raw):
                raise StratumNormError(f"Standardized score became non-finite for {key!r}")
            z_val = z_raw
            if self._z_clip is not None:
                if z_val > self._z_clip:
                    z_val = self._z_clip
                    clipped = True
                elif z_val < -self._z_clip:
                    z_val = -self._z_clip
                    clipped = True
            z_scores[key] = z_val
            inv_std[key] = inv
            sq_sum += z_val * z_val

        return StandardizedTerrainRow(
            stop_id=stop_id,
            z_scores=z_scores,
            inv_std=inv_std,
            l2_norm=math.sqrt(sq_sum),
            clipped=clipped,
        )

    def transform(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> list[StandardizedTerrainRow]:
        """Standardize a batch of terrain frames independently (row-wise invariant)."""
        return [self.transform_one(row) for row in rows]

    def fit_transform(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> tuple[list[StandardizedTerrainRow], NormalizationDiagnostics]:
        """Fit on rows in a single pass and return standardized rows plus diagnostics."""
        diag = self.fit(rows)
        return self.transform(rows), diag

"""Numerically stable Welford single-pass standardization for stratum terrain features."""

from __future__ import annotations

import bisect
import math
import threading
from typing import Mapping, Sequence

from .contracts import (
    TERRAIN_FEATURE_KEYS,
    CompactStandardizedRow,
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
        self._lock = threading.RLock()
        # A locked baseline freezes Welford statistics so that every query, single
        # lookup, or concurrent batch scores the same outcrop against identical
        # mean/variance instead of statistics recomputed from the request batch.
        self._locked_baseline: dict[str, _WelfordAccumulator] | None = None
        # Sorted raw feature values of the baseline, used for shift-invariant
        # percentile-rank features (ordering is preserved by a global additive offset).
        self._baseline_samples: dict[str, tuple[float, ...]] = {}
        self._accumulators: dict[str, _WelfordAccumulator] = {
            key: _WelfordAccumulator(key, eps=self._eps) for key in self._feature_keys
        }

    @property
    def is_fitted(self) -> bool:
        """Return whether at least one sample has been observed."""
        return all(acc.count > 0 for acc in self._active_accumulators().values())

    def _active_accumulators(self) -> dict[str, _WelfordAccumulator]:
        """Return the locked baseline when present, otherwise the live accumulators."""
        return self._locked_baseline if self._locked_baseline is not None else self._accumulators

    @property
    def has_locked_baseline(self) -> bool:
        """Return whether scoring is pinned to a frozen Welford baseline."""
        return self._locked_baseline is not None

    @property
    def sample_count(self) -> int:
        """Return total number of fitted terrain frames."""
        if not self._feature_keys:
            return 0
        return self._active_accumulators()[self._feature_keys[0]].count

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
        with self._lock:
            if self._locked_baseline is not None:
                raise StratumNormError(
                    "Welford normalizer is pinned to a locked baseline; refit is refused to "
                    "preserve single-vs-batch scoring invariance."
                )
            for row in rows:
                _, fmap = self._extract_feature_map(row)
                for key in self._feature_keys:
                    self._accumulators[key].update(fmap[key])
            return self.diagnostics()

    def fit(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> NormalizationDiagnostics:
        """Reset statistics and perform a single-pass Welford fit on all rows."""
        with self._lock:
            if self._locked_baseline is not None:
                raise StratumNormError(
                    "Welford normalizer is pinned to a locked baseline; fit() is refused."
                )
            self._accumulators = {
                key: _WelfordAccumulator(key, eps=self._eps) for key in self._feature_keys
            }
            return self.partial_fit(rows)

    def merge(self, other: StratumWelfordNormalizer) -> NormalizationDiagnostics:
        """Merge statistics from another fitted normalizer with matching keys."""
        if other._feature_keys != self._feature_keys:
            raise StratumNormError("Cannot merge normalizers with mismatched feature_keys.")
        with self._lock:
            if self._locked_baseline is not None:
                raise StratumNormError(
                    "Welford normalizer is pinned to a locked baseline; merge() is refused."
                )
            for key in self._feature_keys:
                self._accumulators[key].merge_from(other._accumulators[key])
            return self.diagnostics()

    def lock_baseline(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]] | None = None
    ) -> NormalizationDiagnostics:
        """Freeze Welford statistics as the immutable scoring baseline.

        When ``rows`` is provided, fit a fresh single-pass statistic first. Once
        locked, every :meth:`transform_one` call uses these frozen statistics,
        guaranteeing that the same outcrop receives identical z-scores whether it
        arrives alone, inside a mixed batch, or via a concurrent worker.
        """
        with self._lock:
            captured: dict[str, list[float]] = {key: [] for key in self._feature_keys}
            if rows is not None:
                if not rows:
                    raise StratumNormError("Cannot lock a Welford baseline on an empty sequence.")
                fresh: dict[str, _WelfordAccumulator] = {
                    key: _WelfordAccumulator(key, eps=self._eps) for key in self._feature_keys
                }
                for row in rows:
                    _, fmap = self._extract_feature_map(row)
                    for key in self._feature_keys:
                        fresh[key].update(fmap[key])
                        captured[key].append(fmap[key])
                self._accumulators = fresh
            if not all(acc.count > 0 for acc in self._accumulators.values()):
                raise StratumNormError("Cannot lock baseline before every feature has observations.")
            # Deep-copy via snapshot/load so later live updates never alias the baseline.
            self._locked_baseline = {
                key: self._clone_accumulator(acc) for key, acc in self._accumulators.items()
            }
            if rows is not None:
                self._baseline_samples = {
                    key: tuple(sorted(values)) for key, values in captured.items()
                }
            return self.diagnostics()

    def unlock_baseline(self) -> None:
        """Release the locked baseline (mainly used by tests and policy re-baselining)."""
        with self._lock:
            self._locked_baseline = None
            self._baseline_samples = {}

    def baseline_percentile_rank(self, feature_name: str, raw_value: float) -> float:
        """Return a shift-invariant, baseline-locked percentile rank in the range (-0.5, 0.5].

        The rank is the empirical CDF position of ``raw_value`` within the frozen baseline
        distribution, minus 0.5 so the median maps to 0. Because it depends only on
        ordering, adding any common offset to the whole feed leaves every rank unchanged,
        while the frozen baseline keeps it independent of request-batch composition.
        """
        with self._lock:
            samples = self._baseline_samples.get(feature_name)
            if not samples:
                return 0.0
            if not math.isfinite(raw_value):
                raise StratumNormError(f"Non-finite value for percentile rank {feature_name!r}")
            position = bisect.bisect_right(samples, float(raw_value))
            return position / len(samples) - 0.5

    @staticmethod
    def _clone_accumulator(acc: _WelfordAccumulator) -> _WelfordAccumulator:
        clone = _WelfordAccumulator(acc.feature_name, eps=acc.eps)
        clone.count = acc.count
        clone.mean = acc.mean
        clone.m2 = acc.m2
        return clone

    def load_snapshot(self, stats_map: Mapping[str, Mapping[str, float]]) -> None:
        """Restore locked Welford statistics from serialized policy baseline."""
        with self._lock:
            restored: dict[str, _WelfordAccumulator] = {}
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
                restored[key] = acc
            self._accumulators = {key: self._clone_accumulator(acc) for key, acc in restored.items()}
            self._locked_baseline = restored

    def export_snapshot(self) -> dict[str, dict[str, float | int]]:
        """Export Welford running stats as plain JSON-serializable dicts."""
        with self._lock:
            source = self._active_accumulators()
            return {
                key: {
                    "count": acc.count,
                    "mean": acc.mean,
                    "m2": acc.m2,
                    "variance": acc.variance(),
                    "std_eps": acc.std_with_eps(),
                }
                for key, acc in source.items()
            }

    def diagnostics(self) -> NormalizationDiagnostics:
        """Return immutable Welford running stats and constant-feature summary."""
        with self._lock:
            source = self._active_accumulators()
            stats_by_feature = {key: acc.snapshot() for key, acc in source.items()}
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

        with self._lock:
            for key in self._feature_keys:
                acc = self._active_accumulators()[key]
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

        elevation_rank = 0.0
        if self._baseline_samples.get("trail_elevation_m"):
            elevation_rank = self.baseline_percentile_rank(
                "trail_elevation_m", fmap["trail_elevation_m"]
            )

        return StandardizedTerrainRow(
            stop_id=stop_id,
            z_scores=z_scores,
            inv_std=inv_std,
            l2_norm=math.sqrt(sq_sum),
            clipped=clipped,
            elevation_percentile=elevation_rank,
        )

    def transform(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> list[StandardizedTerrainRow]:
        """Standardize a batch of terrain frames independently (row-wise invariant)."""
        return [self.transform_one(row) for row in rows]

    def transform_with_centering(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> list[StandardizedTerrainRow]:
        """Return locked absolute z-scores together with batch-centered z and elevation ranks.

        The absolute ``z_scores`` use the frozen baseline mean/std and are therefore
        identical for an outcrop across every batch composition (single lookup, padded
        batch, concurrent worker). The centered view subtracts the batch mean and is
        retained for diagnostics and downstream consumers; the production ranker relies
        on the absolute z plus the datum-shift-invariant ``elevation_percentile`` for
        scoring so that decisions are independent of batch composition.
        """
        if not self.is_fitted:
            raise StratumNormError("StratumWelfordNormalizer must be fitted before transform.")
        if not rows:
            raise StratumNormError("Cannot center-standardize an empty sequence.")

        with self._lock:
            parsed_rows = [self._extract_feature_map(row) for row in rows]
            n = len(parsed_rows)
            has_elev_baseline = bool(self._baseline_samples.get("trail_elevation_m"))
            # Single streaming pass: locked absolute z, inverse std, and running sums.
            payload: list[tuple[str, dict[str, float], dict[str, float], float, float]] = []
            z_sums = {key: 0.0 for key in self._feature_keys}
            for stop_id, fmap in parsed_rows:
                z_scores: dict[str, float] = {}
                inv_std: dict[str, float] = {}
                sq_sum = 0.0
                for key in self._feature_keys:
                    acc = self._active_accumulators()[key]
                    inv = 1.0 / acc.std_with_eps()
                    z_raw = (fmap[key] - acc.mean) * inv
                    if not math.isfinite(z_raw):
                        raise StratumNormError(f"Standardized score became non-finite for {key!r}")
                    z_scores[key] = z_raw
                    inv_std[key] = inv
                    z_sums[key] += z_raw
                    sq_sum += z_raw * z_raw
                elev_rank = (
                    self.baseline_percentile_rank("trail_elevation_m", fmap["trail_elevation_m"])
                    if has_elev_baseline
                    else 0.0
                )
                payload.append((stop_id, z_scores, inv_std, math.sqrt(sq_sum), elev_rank))

            centers = {key: total / n for key, total in z_sums.items()}

            centered_rows: list[StandardizedTerrainRow] = []
            for stop_id, z_scores, inv_std, abs_norm, elev_rank in payload:
                clipped = False
                centered: dict[str, float] = {}
                centered_sq = 0.0
                for key in self._feature_keys:
                    cval = z_scores[key] - centers[key]
                    centered[key] = cval
                    centered_sq += cval * cval
                    if self._z_clip is not None and (cval > self._z_clip or cval < -self._z_clip):
                        clipped = True
                centered_rows.append(
                    StandardizedTerrainRow(
                        stop_id=stop_id,
                        z_scores=z_scores,
                        inv_std=inv_std,
                        l2_norm=abs_norm,
                        clipped=clipped,
                        centered_z_scores=centered,
                        centered_l2_norm=math.sqrt(centered_sq),
                        elevation_percentile=elev_rank,
                    )
                )
            return centered_rows

    def fit_transform(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> tuple[list[StandardizedTerrainRow], NormalizationDiagnostics]:
        """Return standardized rows plus diagnostics against the locked baseline.

        With a locked baseline the fit step is skipped and the frozen mean / variance /
        eps are reused for every row, so request batches can never re-baseline each
        other: the same outcrop maps to the identical z-score regardless of whether it
        arrives alone, in a padded batch, or through a concurrent worker. Additive
        datum shifts move every z-score by the same constant, preserving all relative
        structure; downstream risk logic relies on shift-invariant quantities.
        """
        if self._locked_baseline is None:
            self.fit(rows)
            return self.transform(rows), self.diagnostics()
        return self.transform_with_centering(rows), self.diagnostics()

    def transform_compact(
        self, rows: Sequence[TerrainFeatureFrame | Mapping[str, float]]
    ) -> list[CompactStandardizedRow]:
        """High-throughput locked-baseline standardization returning compact tuple rows.

        Stores fixed-order float tuples rather than per-row dicts, roughly halving peak
        memory on 100k+ streams. Requires a locked baseline; absolute z uses frozen
        mean/std so the same outcrop is identical across batches and concurrent workers,
        and the elevation percentile rank gives a datum-shift-invariant altitude signal.
        """
        if self._locked_baseline is None:
            raise StratumNormError(
                "transform_compact requires a locked baseline; call lock_baseline() first."
            )
        if not self.is_fitted:
            raise StratumNormError("StratumWelfordNormalizer must be fitted before transform.")
        if not rows:
            raise StratumNormError("Cannot compact-standardize an empty sequence.")

        nfeat = len(self._feature_keys)
        elev_idx = self._feature_keys.index("trail_elevation_m")
        with self._lock:
            accs = [self._active_accumulators()[key] for key in self._feature_keys]
            invs = tuple(1.0 / acc.std_with_eps() for acc in accs)
            means = tuple(acc.mean for acc in accs)
            has_elev_baseline = bool(self._baseline_samples.get("trail_elevation_m"))
            elev_samples = self._baseline_samples.get("trail_elevation_m", ())
            elev_n = len(elev_samples)

            compact: list[CompactStandardizedRow] = []
            for row in rows:
                stop_id, fmap = self._extract_feature_map(row)
                vals = tuple(
                    (fmap[key] - means[i]) * invs[i] for i, key in enumerate(self._feature_keys)
                )
                for i, v in enumerate(vals):
                    if not math.isfinite(v):
                        raise StratumNormError(
                            f"Standardized score became non-finite for {self._feature_keys[i]!r}"
                        )
                abs_norm = math.sqrt(sum(v * v for v in vals))
                if has_elev_baseline:
                    elev_rank = bisect.bisect_right(elev_samples, fmap[self._feature_keys[elev_idx]]) / elev_n - 0.5
                else:
                    elev_rank = 0.0
                compact.append(
                    CompactStandardizedRow(
                        stop_id=stop_id,
                        z_values=vals,
                        inv_std_values=invs,
                        l2_norm=abs_norm,
                        centered_values=(),
                        centered_l2_norm=0.0,
                        clipped=bool(
                            self._z_clip is not None
                            and any(v > self._z_clip or v < -self._z_clip for v in vals)
                        ),
                        elevation_percentile=elev_rank,
                    )
                )
            return compact

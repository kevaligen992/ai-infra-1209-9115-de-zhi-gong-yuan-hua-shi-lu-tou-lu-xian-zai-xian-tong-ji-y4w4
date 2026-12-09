"""Tests for locked-baseline standardization and cross-batch / datum-shift invariance."""

from __future__ import annotations

import math
import unittest

from geopark_fossil_rank.stratum_welford_norm import (
    CompactStandardizedRow,
    StratumNormError,
    StratumWelfordNormalizer,
    TerrainFeatureFrame,
)


def _frames(prefix: str, n: int) -> list[TerrainFeatureFrame]:
    return [
        TerrainFeatureFrame(
            f"{prefix}{i}",
            18.0 + (i % 30),
            12.0 + (i % 40),
            320.0 + (i % 600),
            0.12 + (i % 25) / 100.0,
        )
        for i in range(n)
    ]


class TestLockedBaselineInvariance(unittest.TestCase):
    def setUp(self) -> None:
        self.seed = _frames("B", 400)
        self.probe = _frames("P", 12)

    def test_locked_baseline_refit_is_refused(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.lock_baseline(self.seed)
        self.assertTrue(norm.has_locked_baseline)
        with self.assertRaises(StratumNormError):
            norm.fit(self.probe)
        with self.assertRaises(StratumNormError):
            norm.partial_fit(self.probe)

    def test_same_outcrop_identical_across_batch_compositions(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.lock_baseline(self.seed)
        full = norm.transform(self.probe)
        target = self.probe[5]
        alone = norm.transform_one(target)
        small_batch = norm.transform([target, self.probe[0]])
        full_row = next(r for r in full if r.stop_id == target.stop_id)
        small_row = next(r for r in small_batch if r.stop_id == target.stop_id)
        for key in full_row.z_scores:
            self.assertEqual(alone.z_scores[key], full_row.z_scores[key])
            self.assertEqual(small_row.z_scores[key], full_row.z_scores[key])

    def test_compact_path_requires_locked_baseline(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.fit(self.seed)
        with self.assertRaises(StratumNormError):
            norm.transform_compact(self.probe)

    def test_compact_and_dict_paths_are_numerically_equivalent(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.lock_baseline(self.seed)
        dict_rows = norm.transform(self.probe)
        compact_rows = norm.transform_compact(self.probe)
        self.assertIsInstance(compact_rows[0], CompactStandardizedRow)
        for d, c in zip(dict_rows, compact_rows):
            self.assertEqual(d.stop_id, c.stop_id)
            for i, key in enumerate(norm._feature_keys):
                self.assertAlmostEqual(d.z_scores[key], c.z_values[i], places=12)
            self.assertAlmostEqual(d.elevation_percentile, c.elevation_percentile, places=12)

    def test_elevation_percentile_rank_is_shift_invariant_and_bounded(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.lock_baseline(self.seed)
        frame = self.probe[3]
        base_rank = norm.baseline_percentile_rank("trail_elevation_m", frame.trail_elevation_m)
        self.assertGreaterEqual(base_rank, -0.5)
        self.assertLessEqual(base_rank, 0.5)
        # Shifting BOTH the baseline and the probe by a common offset preserves the
        # rank exactly because it depends on ordering rather than absolute magnitude.
        shifted_seed = [
            TerrainFeatureFrame(f.stop_id, f.slope_dip_deg, f.cliff_moisture_pct,
                                f.trail_elevation_m + 100000.0, f.scree_index)
            for f in self.seed
        ]
        norm2 = StratumWelfordNormalizer(eps=1e-8)
        norm2.lock_baseline(shifted_seed)
        shifted_probe = TerrainFeatureFrame(
            frame.stop_id, frame.slope_dip_deg, frame.cliff_moisture_pct,
            frame.trail_elevation_m + 100000.0, frame.scree_index,
        )
        self.assertAlmostEqual(
            base_rank,
            norm2.baseline_percentile_rank("trail_elevation_m", shifted_probe.trail_elevation_m),
            places=12,
        )

    def test_uniform_feed_offset_preserves_all_non_elevation_z_scores(self) -> None:
        norm = StratumWelfordNormalizer(eps=1e-8)
        norm.lock_baseline(self.seed)
        before = norm.transform(self.probe)
        offset_seed = [
            TerrainFeatureFrame(f.stop_id, f.slope_dip_deg, f.cliff_moisture_pct,
                                f.trail_elevation_m + 50000.0, f.scree_index)
            for f in self.seed
        ]
        offset_probe = [
            TerrainFeatureFrame(f.stop_id, f.slope_dip_deg, f.cliff_moisture_pct,
                                f.trail_elevation_m + 50000.0, f.scree_index)
            for f in self.probe
        ]
        norm2 = StratumWelfordNormalizer(eps=1e-8)
        norm2.lock_baseline(offset_seed)
        after = norm2.transform(offset_probe)
        for b, a in zip(before, after):
            # All four z-scores and the elevation rank survive a uniform datum shift.
            for key in b.z_scores:
                self.assertAlmostEqual(b.z_scores[key], a.z_scores[key], places=9)
            self.assertAlmostEqual(b.elevation_percentile, a.elevation_percentile, places=12)


if __name__ == "__main__":
    unittest.main()

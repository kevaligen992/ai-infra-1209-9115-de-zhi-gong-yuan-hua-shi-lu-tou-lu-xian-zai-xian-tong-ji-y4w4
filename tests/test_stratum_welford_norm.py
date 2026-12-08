"""Unit tests for stratum_welford_norm single-pass online standardization."""

from __future__ import annotations

import math
import unittest

from geopark_fossil_rank.stratum_welford_norm import (
    StratumNormError,
    StratumWelfordNormalizer,
    TerrainFeatureFrame,
)


class TestStratumWelfordNormalizer(unittest.TestCase):
    def test_high_offset_and_zero_variance_stability(self) -> None:
        offset = 1e5
        rows = [
            TerrainFeatureFrame(
                stop_id=f"S{i}",
                slope_dip_deg=25.0,
                cliff_moisture_pct=15.0,
                trail_elevation_m=offset + delta,
                scree_index=0.20,
            )
            for i, delta in enumerate((-0.002, -0.001, 0.0, 0.001, 0.002))
        ]
        normalizer = StratumWelfordNormalizer(eps=1e-8)
        transformed, diag = normalizer.fit_transform(rows)

        self.assertEqual(diag.sample_count, 5)
        self.assertIn("slope_dip_deg", diag.zero_variance_features)
        self.assertIn("cliff_moisture_pct", diag.zero_variance_features)
        self.assertIn("scree_index", diag.zero_variance_features)
        self.assertNotIn("trail_elevation_m", diag.zero_variance_features)

        elev_stats = diag.stats_by_feature["trail_elevation_m"]
        self.assertAlmostEqual(elev_stats.mean, offset, places=9)
        self.assertAlmostEqual(elev_stats.variance, 2e-6, places=10)

        for row in transformed:
            for key, z_val in row.z_scores.items():
                self.assertTrue(math.isfinite(z_val))
            for key, inv_std in row.inv_std.items():
                self.assertTrue(math.isfinite(inv_std))
            self.assertEqual(row.z_scores["slope_dip_deg"], 0.0)
            self.assertAlmostEqual(row.inv_std["slope_dip_deg"], 1.0 / math.sqrt(1e-8), places=4)

    def test_streaming_partial_fit_and_parallel_merge_equivalence(self) -> None:
        all_rows = [
            TerrainFeatureFrame("A1", 18.0, 12.0, 320.0, 0.12),
            TerrainFeatureFrame("A2", 24.0, 15.5, 410.0, 0.19),
            TerrainFeatureFrame("A3", 31.0, 19.0, 480.0, 0.25),
            TerrainFeatureFrame("B1", 22.0, 14.0, 390.0, 0.17),
            TerrainFeatureFrame("B2", 36.0, 21.0, 560.0, 0.31),
        ]
        full_norm = StratumWelfordNormalizer(eps=1e-8)
        full_diag = full_norm.fit(all_rows)

        part_a = StratumWelfordNormalizer(eps=1e-8)
        part_a.fit(all_rows[:3])
        part_b = StratumWelfordNormalizer(eps=1e-8)
        part_b.fit(all_rows[3:])
        merged_diag = part_a.merge(part_b)

        for key in full_diag.stats_by_feature:
            self.assertAlmostEqual(
                full_diag.stats_by_feature[key].mean,
                merged_diag.stats_by_feature[key].mean,
                places=10,
            )
            self.assertAlmostEqual(
                full_diag.stats_by_feature[key].variance,
                merged_diag.stats_by_feature[key].variance,
                places=10,
            )

    def test_snapshot_roundtrip_preserves_locked_stats(self) -> None:
        rows = [
            TerrainFeatureFrame("R1", 20.0, 10.0, 300.0, 0.10),
            TerrainFeatureFrame("R2", 30.0, 20.0, 500.0, 0.30),
        ]
        src = StratumWelfordNormalizer(eps=1e-8)
        src.fit(rows)
        snap = src.export_snapshot()

        restored = StratumWelfordNormalizer(eps=1e-8)
        restored.load_snapshot(snap)
        probe = TerrainFeatureFrame("P1", 25.0, 15.0, 400.0, 0.20)
        z_src = src.transform_one(probe)
        z_res = restored.transform_one(probe)
        self.assertEqual(z_src.z_scores, z_res.z_scores)

    def test_z_clipping_bounds_extreme_outliers(self) -> None:
        rows = [
            TerrainFeatureFrame("N1", 20.0, 14.0, 400.0, 0.15),
            TerrainFeatureFrame("N2", 22.0, 16.0, 420.0, 0.17),
        ]
        norm = StratumWelfordNormalizer(eps=1e-8, z_clip=5.0)
        norm.fit(rows)
        extreme = TerrainFeatureFrame("OUT", 250.0, 14.0, 400.0, 0.15)
        res = norm.transform_one(extreme)
        self.assertTrue(res.clipped)
        self.assertEqual(res.z_scores["slope_dip_deg"], 5.0)

    def test_transform_before_fit_and_empty_fit_raise(self) -> None:
        norm = StratumWelfordNormalizer()
        with self.assertRaises(StratumNormError):
            norm.fit([])
        with self.assertRaises(StratumNormError):
            norm.transform_one(TerrainFeatureFrame("X", 20.0, 10.0, 300.0, 0.1))

    def test_non_finite_feature_rejected(self) -> None:
        norm = StratumWelfordNormalizer()
        with self.assertRaises(StratumNormError):
            norm.fit([TerrainFeatureFrame("BAD", float("inf"), 10.0, 300.0, 0.1)])


if __name__ == "__main__":
    unittest.main()

"""Public exports for Welford single-pass stratum terrain normalization."""

from .contracts import (
    TERRAIN_FEATURE_KEYS,
    CompactStandardizedRow,
    NormalizationDiagnostics,
    StandardizedTerrainRow,
    StratumNormError,
    TerrainFeatureFrame,
    WelfordRunningStats,
)
from .service import StratumWelfordNormalizer

__all__ = [
    "CompactStandardizedRow",
    "NormalizationDiagnostics",
    "StandardizedTerrainRow",
    "StratumNormError",
    "StratumWelfordNormalizer",
    "TERRAIN_FEATURE_KEYS",
    "TerrainFeatureFrame",
    "WelfordRunningStats",
]

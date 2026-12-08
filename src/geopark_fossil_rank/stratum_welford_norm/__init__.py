"""Public exports for Welford single-pass stratum terrain normalization."""

from .contracts import (
    TERRAIN_FEATURE_KEYS,
    NormalizationDiagnostics,
    StandardizedTerrainRow,
    StratumNormError,
    TerrainFeatureFrame,
    WelfordRunningStats,
)
from .service import StratumWelfordNormalizer

__all__ = [
    "TERRAIN_FEATURE_KEYS",
    "NormalizationDiagnostics",
    "StandardizedTerrainRow",
    "StratumNormError",
    "StratumWelfordNormalizer",
    "TerrainFeatureFrame",
    "WelfordRunningStats",
]

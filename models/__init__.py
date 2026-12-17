"""
NBA Quant Analyzer - Models Package.

Next-generation projection engine with:
- ML-based projections (XGBoost/Ridge)
- Automatic distribution selection (Normal/NegativeBinomial/Poisson)
- Empirically calibrated contextual factors
- Copula-based correlation for combo stats (PRA, PR, PA, RA)
- Isotonic/Platt calibration
- Betting logic: Edge, Kelly, filters
"""

from .projection import ProjectionModel, FeatureEngineer
from .distribution import DistributionSelector, fit_distribution
from .factors import FactorCalibrator, estimate_factors
from .correlation import CopulaModel, estimate_correlation_matrix
from .calibrator import ProbabilityCalibrator
from .betting import (
    BetConfig, BetRecommendation, evaluate_bet, filter_bets,
    get_bet_config, calculate_edge, kelly_fraction, american_to_decimal
)

__all__ = [
    "ProjectionModel",
    "FeatureEngineer",
    "DistributionSelector",
    "fit_distribution",
    "FactorCalibrator",
    "estimate_factors",
    "CopulaModel",
    "estimate_correlation_matrix",
    "ProbabilityCalibrator",
    "BetConfig",
    "BetRecommendation",
    "evaluate_bet",
    "filter_bets",
    "get_bet_config",
    "calculate_edge",
    "kelly_fraction",
    "american_to_decimal",
]
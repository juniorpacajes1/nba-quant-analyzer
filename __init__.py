"""
NBA Quant Analyzer - Production-grade NBA player prop betting analysis.

Features:
- Multi-season walk-forward backtesting
- Empirically calibrated contextual factors (home, opponent, pace, rest, usage)
- Automatic distribution selection (Normal, NegBin, Poisson, Gamma, LogNormal)
- Gaussian copula for joint (PTS, REB, AST) distribution -> coherent combo stats
- Isotonic/Platt/Temperature probability calibration
- Kelly criterion betting simulation with risk management
"""

__version__ = "2.0.0"

# Models
from .models import (
    ProjectionModel,
    FeatureEngineer,
    DistributionSelector,
    fit_distribution,
    FactorCalibrator,
    estimate_factors,
    CopulaModel,
    estimate_correlation_matrix,
    ProbabilityCalibrator,
)

# Data
from .data import (
    NBAClient,
    APIConfig,
    BaseOddsClient,
    SportsGameOddsClient,
    TheOddsAPIClient,
    create_odds_client,
    InjuriesClient,
    DataPipeline,
)

# Backtesting
from .backtesting import (
    WalkForwardValidator,
    WalkForwardConfig,
    WalkForwardResults,
    PredictionRecord,
    CalibrationAnalyzer,
    CalibrationResult,
    BacktestMetrics,
    MetricsCalculator,
    StatMetrics,
    GradeMetrics,
    BacktestReport,
)

__all__ = [
    # Models
    "ProjectionModel",
    "FeatureEngineer",
    "DistributionSelector",
    "fit_distribution",
    "FactorCalibrator",
    "estimate_factors",
    "CopulaModel",
    "estimate_correlation_matrix",
    "ProbabilityCalibrator",
    # Data
    "NBAClient",
    "APIConfig",
    "BaseOddsClient",
    "SportsGameOddsClient",
    "TheOddsAPIClient",
    "create_odds_client",
    "InjuriesClient",
    "DataPipeline",
    # Backtesting
    "WalkForwardValidator",
    "WalkForwardConfig",
    "WalkForwardResults",
    "PredictionRecord",
    "CalibrationAnalyzer",
    "CalibrationResult",
    "BacktestMetrics",
    "MetricsCalculator",
    "StatMetrics",
    "GradeMetrics",
    "BacktestReport",
]
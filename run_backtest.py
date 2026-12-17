#!/usr/bin/env python
"""
Run Backtest on Historical NBA Data.

This script:
1. Loads historical gamelogs from cache or NBA API
2. Runs walk-forward validation
3. Analyzes calibration
4. Generates HTML report
5. Prints summary metrics

Usage:
    python run_backtest.py --season 2024-25 --stats PTS REB AST
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data.nba_client import NBAClient, APIConfig
from backtesting.walkforward import WalkForwardValidator, WalkForwardConfig
from backtesting.calibration import CalibrationAnalyzer
from backtesting.metrics import MetricsCalculator
from backtesting.report import BacktestReport
from models.projection_fast import FastProjectionModel as ProjectionModel
from models.distribution import DistributionSelector
from models.factors import FactorCalibrator


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


def build_baseline_predictor(stat: str):
    """Create a simple baseline predictor for backtesting."""
    model = ProjectionModel(stat=stat, model_type="ridge")

    class Predictor:
        def __init__(self, model, stat):
            self.model = model
            self.stat = stat

        def predict(self, player_hist, line_row, df_teams):
            target_date = line_row["game_date"]
            line = line_row["line"]
            player_id = line_row["player_id"]
            opponent = line_row.get("opponent", "")
            is_home = line_row.get("is_home", True)

            # Use the fast predict_latest method
            proj, prob_over, prob_under = self.model.predict_latest(
                player_hist, df_teams, target_date, line, is_home, opponent
            )
            return proj, prob_over, prob_under

    return Predictor(model, stat)


def run_backtest(
    season: str = "2024-25",
    stats: list[str] = None,
    output_dir: Path = Path("backtest_output"),
    min_train: int = 500,
    step_days: int = 7
):
    """Run complete backtest pipeline."""
    stats = stats or ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Starting backtest for {season} | Stats: {stats}")

    # 1. Load data
    logger.info("Loading NBA data...")
    nba = NBAClient(APIConfig(cache_dir=Path("data/cache/nba")))
    df_teams = nba.get_team_metrics(season)
    df_gamelogs = nba.get_all_gamelogs_enriched(season)

    logger.info(f"  Teams: {len(df_teams)}, Gamelogs: {len(df_gamelogs)}")

    # 2. Prepare lines data (using actuals as proxy for historical lines)
    # In production, you'd load real historical lines from your cache/database
    logger.info("Preparing lines data...")
    lines_data = []
    for stat in stats:
        if stat in df_gamelogs.columns:
            stat_df = df_gamelogs[["GAME_DATE_DT", "PLAYER_ID", stat]].copy()
            stat_df = stat_df.dropna()
            stat_df = stat_df.rename(columns={
                "GAME_DATE_DT": "game_date",
                "PLAYER_ID": "player_id",
                stat: "line"
            })
            stat_df["stat"] = stat
            stat_df["player_name"] = stat_df["player_id"].map(
                dict(zip(df_gamelogs["PLAYER_ID"], df_gamelogs["PLAYER_NAME"]))
            )
            # Add home/away and opponent info
            stat_df = stat_df.merge(
                df_gamelogs[["GAME_DATE_DT", "PLAYER_ID", "LOC", "OPP_ABBR"]].drop_duplicates(),
                left_on=["game_date", "player_id"],
                right_on=["GAME_DATE_DT", "PLAYER_ID"],
                how="left"
            )
            stat_df["is_home"] = stat_df["LOC"] == "Local"
            stat_df["opponent"] = stat_df["OPP_ABBR"]
            lines_data.append(stat_df)

    lines_df = pd.concat(lines_data, ignore_index=True)
    logger.info(f"  Total lines: {len(lines_df)}")

    # 3. Train models for each stat
    logger.info("Training projection models...")
    predictors = {}
    for stat in stats:
        if stat in ["PRA", "PR", "PA", "RA"]:
            # Combo stats - use component models
            continue
        try:
            model = ProjectionModel(stat=stat, model_type="ridge")
            model.fit(df_gamelogs, df_teams)
            predictors[stat] = model  # Store the model directly
            logger.info(f"  {stat}: MAE={model.train_metrics_.get('train_mae', 0):.2f}")
        except Exception as e:
            logger.warning(f"  Failed to train {stat}: {e}")

    # 4. Walk-forward validation
    logger.info("Running walk-forward validation...")
    config = WalkForwardConfig(
        season=season,
        stats=stats,
        min_games_train=min_train,
        step_days=step_days,
        cache_dir=output_dir / "wf_cache"
    )

    def multi_predictor(train_df, train_teams, **kwargs):
        """Factory that returns a predictor using pre-trained models."""
        class Predictor:
            def __init__(self, predictors, stats):
                self.predictors = predictors
                self.stats = stats

            def predict(self, player_hist, line_row, df_teams):
                stat = line_row["stat"]
                if stat in self.predictors:
                    return self.predictors[stat].predict_latest(
                        player_hist, df_teams, line_row["game_date"],
                        line_row["line"], line_row.get("is_home", True),
                        line_row.get("opponent", "")
                    )
                line = line_row["line"]
                return line, 0.5, 0.5

        return Predictor(predictors, stats)

    validator = WalkForwardValidator(config)
    results = validator.run(
        multi_predictor,
        df_gamelogs, df_teams, lines_df
    )

    logger.info(f"Generated {len(results.predictions)} predictions")

    # 5. Calibration analysis
    logger.info("Analyzing calibration...")
    analyzer = CalibrationAnalyzer(results, n_bins=10)
    analyzer.analyze_all(by_stat=True, by_model=True)

    # 6. Metrics
    logger.info("Computing metrics...")
    calc = MetricsCalculator(results)
    metrics = calc.compute_all()

    # 7. Generate report
    logger.info("Generating HTML report...")
    report = BacktestReport.from_results(
        results,
        lines_df=lines_df,
        odds_df=None,
        output_path=output_dir / f"backtest_report_{season}_{date.today()}.html"
    )

    # 8. Print summary
    print("\n" + "=" * 60)
    print(f"BACKTEST SUMMARY - {season}")
    print("=" * 60)
    print(f"Total Predictions: {metrics.overall['n_predictions']}")
    print(f"Date Range: {metrics.overall['date_range']}")
    print(f"MAE: {metrics.overall['mae']:.2f}")
    print(f"RMSE: {metrics.overall['rmse']:.2f}")
    print(f"Bias: {metrics.overall['bias']:+.2f}")
    print(f"Correlation: {metrics.overall['correlation']:.3f}")
    print(f"Brier Score (OVER): {metrics.overall['brier_over']:.4f}")
    print(f"Hit Rate OVER: {metrics.overall['hit_rate_over']*100:.1f}%")

    print("\nBy Stat:")
    for stat, m in metrics.by_stat.items():
        print(f"  {stat:5s}: MAE={m.mae:.2f}, RMSE={m.rmse:.2f}, Bias={m.bias:+.2f}, "
              f"Brier={m.brier_over:.4f}, ECE={m.ece_over:.4f}")

    if metrics.statistical_tests:
        print("\nStatistical Tests:")
        for test, res in metrics.statistical_tests.items():
            sig = "✓" if res.get("significant") or res.get("well_calibrated") else "✗"
            print(f"  {test}: {sig} {res}")

    print(f"\nReport saved to: {output_dir / f'backtest_report_{season}_{date.today()}.html'}")
    print("=" * 60)

    return results, metrics, analyzer


def main():
    parser = argparse.ArgumentParser(description="Run NBA backtest")
    parser.add_argument("--season", default="2024-25", help="NBA season (e.g., 2024-25)")
    parser.add_argument("--stats", nargs="+", default=["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"])
    parser.add_argument("--output", default="backtest_output", help="Output directory")
    parser.add_argument("--min-train", type=int, default=500, help="Minimum training games")
    parser.add_argument("--step-days", type=int, default=7, help="Retrain frequency (days)")
    args = parser.parse_args()

    run_backtest(
        season=args.season,
        stats=args.stats,
        output_dir=Path(args.output),
        min_train=args.min_train,
        step_days=args.step_days
    )


if __name__ == "__main__":
    main()
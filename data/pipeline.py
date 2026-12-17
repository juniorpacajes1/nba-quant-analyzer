"""
Daily Data Pipeline for NBA Quant Analyzer.

Orchestrates the complete data flow:
1. Fetch NBA stats (teams, gamelogs)
2. Fetch odds (games + props)
3. Fetch injuries
4. Run model training/calibration
5. Generate predictions for today's slate
6. Store everything for backtesting
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, date
from pathlib import Path
from typing import Optional

import pandas as pd

# Absolute imports that work both as package and script
try:
    from nba_analyzer.data.nba_client import NBAClient, APIConfig as NBAConfig
    from nba_analyzer.data.odds_client import create_odds_client, APIConfig as OddsConfig
    from nba_analyzer.data.injuries_client import InjuriesClient, InjuriesConfig
    from nba_analyzer.models.projection import ProjectionModel
    from nba_analyzer.models.distribution import DistributionSelector
    from nba_analyzer.models.factors import FactorCalibrator
    from nba_analyzer.models.correlation import estimate_player_correlation
    from nba_analyzer.models.calibrator import ProbabilityCalibrator
    from nba_analyzer.backtesting.walkforward import WalkForwardValidator, WalkForwardConfig
    from nba_analyzer.backtesting.calibration import CalibrationAnalyzer
    from nba_analyzer.backtesting.metrics import MetricsCalculator
    from nba_analyzer.backtesting.report import BacktestReport
except ImportError:
    # Fallback for direct script execution
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from data.nba_client import NBAClient, APIConfig as NBAConfig
    from data.odds_client import create_odds_client, APIConfig as OddsConfig
    from data.injuries_client import InjuriesClient, InjuriesConfig
    from models.projection import ProjectionModel
    from models.distribution import DistributionSelector
    from models.factors import FactorCalibrator
    from models.correlation import estimate_player_correlation
    from models.calibrator import ProbabilityCalibrator
    from backtesting.walkforward import WalkForwardValidator, WalkForwardConfig
    from backtesting.calibration import CalibrationAnalyzer
    from backtesting.metrics import MetricsCalculator
    from backtesting.report import BacktestReport

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the daily pipeline."""
    season: str = "2024-25"
    odds_provider: str = "sportsgameodds"  # or "theoddsapi"
    odds_api_key: str = ""
    nba_config: NBAConfig = None
    odds_config: OddsConfig = None
    injuries_config: InjuriesConfig = None
    output_dir: Path = Path("data/pipeline_output")
    run_backtest: bool = True
    retrain_models: bool = True
    calibrate: bool = True


class DataPipeline:
    """
    Main pipeline orchestrator.

    Usage:
        pipeline = DataPipeline(config)
        results = pipeline.run_daily()
    """

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize clients
        self.nba = NBAClient(config.nba_config or NBAConfig())
        self.odds = create_odds_client(config.odds_provider, config.odds_api_key, config.odds_config or OddsConfig())
        self.injuries = InjuriesClient(config.injuries_config or InjuriesConfig())

        # State
        self.df_teams: Optional[pd.DataFrame] = None
        self.df_gamelogs: Optional[pd.DataFrame] = None
        self.odds_games: list = []
        self.injury_data: dict = {}
        self.models: dict[str, ProjectionModel] = {}
        self.factor_calibrator: Optional[FactorCalibrator] = None
        self.prob_calibrator: Optional[ProbabilityCalibrator] = None

    def run_daily(self) -> dict:
        """
        Execute complete daily pipeline.

        Returns:
            Dict with all results and predictions
        """
        logger.info("=" * 50)
        logger.info(f"Starting daily pipeline for {date.today()}")
        logger.info("=" * 50)

        results = {}

        # 1. Fetch NBA data
        logger.info("Step 1/6: Fetching NBA team metrics and gamelogs...")
        self.df_teams = self.nba.get_team_metrics(self.config.season)
        self.df_gamelogs = self.nba.get_all_gamelogs_enriched(self.config.season)
        results["teams"] = len(self.df_teams)
        results["gamelogs"] = len(self.df_gamelogs)

        # 2. Fetch odds
        logger.info("Step 2/6: Fetching odds...")
        odds_response = self.odds.fetch_games(force_refresh=True)
        self.odds_games = odds_response.games
        results["odds_games"] = len(self.odds_games)
        results["odds_remaining"] = odds_response.remaining_credits

        # 3. Fetch injuries
        logger.info("Step 3/6: Fetching injuries...")
        self.injury_data = self.injuries.fetch(force_refresh=True)
        results["injuries"] = len(self.injury_data["injuries_df"])

        # 4. Train/calibrate models
        if self.config.retrain_models:
            logger.info("Step 4/6: Training projection models...")
            self._train_models()

        if self.config.calibrate:
            logger.info("Step 4b/6: Calibrating factors and probabilities...")
            self._calibrate()

        # 5. Generate predictions for today
        logger.info("Step 5/6: Generating predictions for today's slate...")
        predictions = self._generate_predictions()
        results["predictions"] = len(predictions)

        # 6. Backtest (if enabled and enough history)
        if self.config.run_backtest:
            logger.info("Step 6/6: Running backtest...")
            backtest_results = self._run_backtest()
            results["backtest"] = backtest_results

        # Save outputs
        self._save_outputs(predictions)

        logger.info("Pipeline completed successfully!")
        return results

    def _train_models(self):
        """Train projection models for all stats."""
        stats = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]
        self.models = {}

        for stat in stats:
            try:
                model = ProjectionModel(stat=stat, model_type="ridge")
                model.fit(self.df_gamelogs, self.df_teams)
                self.models[stat] = model
                logger.info(f"  Trained {stat}: MAE={model.train_metrics_.get('train_mae', 0):.2f}")
            except Exception as e:
                logger.error(f"Failed to train {stat}: {e}")

        # Train factor calibrator
        self.factor_calibrator = FactorCalibrator(stats=stats)
        self.factor_calibrator.calibrate(self.df_gamelogs, self.df_teams)

    def _calibrate(self):
        """Calibrate probability outputs."""
        # This would use historical predictions vs outcomes
        # For now, placeholder - requires backtest predictions first
        self.prob_calibrator = ProbabilityCalibrator(method="isotonic")

    def _generate_predictions(self) -> list[dict]:
        """Generate predictions for today's games."""
        predictions = []

        for game in self.odds_games:
            home = game.get("home", "")
            away = game.get("away", "")
            game_id = game.get("id", "")

            # Parse player props for this game
            if self.config.odds_provider == "sportsgameodds":
                raw_props = self.odds.parse_player_props(game.get("_raw_sgo", {}))
            else:
                # Fetch from The Odds API
                markets = ["player_points", "player_rebounds", "player_assists",
                          "player_threes", "player_points_rebounds_assists"]
                props_response = self.odds.fetch_player_props(game_id, markets)
                raw_props = props_response.get("data", {})

            for prop in raw_props:
                pred = self._predict_prop(prop, game)
                if pred:
                    predictions.append(pred)

        return predictions

    def _predict_prop(self, prop: dict, game: dict) -> Optional[dict]:
        """Generate prediction for a single player prop."""
        player_name = prop.get("player", "")
        stat = prop.get("stat", "")
        line = prop.get("line", 0)
        over_odds = prop.get("over", 0)
        under_odds = prop.get("under", 0)

        if stat not in self.models:
            return None

        # Match player to NBA ID
        # (would use fuzzy matching in production)
        player_id = None
        # ... lookup logic

        if not player_id:
            return None

        # Get player history
        player_hist = self.df_gamelogs[self.df_gamelogs["PLAYER_ID"] == player_id]
        if len(player_hist) < 5:
            return None

        # Predict
        model = self.models[stat]
        target_date = pd.Timestamp(game.get("commence", datetime.now()))
        is_home = True  # Would determine from matchup
        opponent = game.get("away") if is_home else game.get("home")

        proj, prob_over, prob_under = model.predict(
            player_hist, self.df_teams, target_date, line, is_home, opponent
        )

        # Apply factors
        if self.factor_calibrator:
            pace = self.df_teams[self.df_teams["TEAM_NAME"] == opponent]["PACE"].values[0] if opponent else 100
            proj = self.factor_calibrator.apply_factors(
                proj, stat, is_home, opponent, self.df_teams,
                pace, rest_days=1, usage_boost=1.0
            )

        # Recalculate prob with adjusted projection
        # ... use distribution selector

        # Calibrate probabilities
        if self.prob_calibrator:
            prob_over = self.prob_calibrator.predict([prob_over], stat, "default", "OVER")[0]
            prob_under = 1 - prob_over

        # Calculate EV
        ev_over = (prob_over * (over_odds - 1)) - (1 - prob_over) if over_odds > 1.01 else -999
        ev_under = (prob_under * (under_odds - 1)) - (1 - prob_under) if under_odds > 1.01 else -999

        return {
            "game_id": game.get("id"),
            "player": player_name,
            "stat": stat,
            "line": line,
            "projection": round(proj, 1),
            "prob_over": round(prob_over, 3),
            "prob_under": round(prob_under, 3),
            "over_odds": over_odds,
            "under_odds": under_odds,
            "ev_over": round(ev_over * 100, 1),
            "ev_under": round(ev_under * 100, 1),
            "recommendation": "OVER" if ev_over > ev_under and ev_over > 0 else ("UNDER" if ev_under > 0 else "PASS"),
            "timestamp": datetime.now().isoformat()
        }

    def _run_backtest(self) -> dict:
        """Run walk-forward backtest on historical data."""
        try:
            # Prepare lines data (would need historical lines)
            # For now, use actuals as "lines" for calibration testing
            lines_df = self.df_gamelogs[["GAME_DATE_DT", "PLAYER_ID", "PTS", "REB", "AST", "FG3M"]].copy()
            lines_df = lines_df.melt(
                id_vars=["GAME_DATE_DT", "PLAYER_ID"],
                value_vars=["PTS", "REB", "AST", "FG3M"],
                var_name="stat", value_name="line"
            )
            lines_df = lines_df.rename(columns={"GAME_DATE_DT": "game_date", "PLAYER_ID": "player_id"})

            # Run walk-forward
            config = WalkForwardConfig(
                season=self.config.season,
                stats=["PTS", "REB", "AST", "FG3M"],
                min_games_train=500,
                step_days=7  # Weekly retrain for speed
            )

            validator = WalkForwardValidator(config)

            # Need a model function that returns predictor
            def model_fn(train_df, train_teams, **kwargs):
                # Simple baseline model for backtest
                from ..models.projection import ProjectionModel
                models = {}
                for stat in ["PTS", "REB", "AST", "FG3M"]:
                    m = ProjectionModel(stat=stat)
                    m.fit(train_df, train_teams)
                    models[stat] = m

                class Predictor:
                    def predict(self, player_hist, line_row, teams):
                        stat = line_row["stat"]
                        if stat in models:
                            return models[stat].predict(
                                player_hist, teams, line_row["game_date"],
                                line_row["line"], True, ""  # simplified
                            )
                        return line_row["line"], 0.5, 0.5

                return Predictor()

            results = validator.run(model_fn, self.df_gamelogs, self.df_teams, lines_df)

            # Analyze
            analyzer = CalibrationAnalyzer(results)
            analyzer.analyze_all()

            calc = MetricsCalculator(results)
            metrics = calc.compute_all()

            # Generate report
            report = BacktestReport.from_results(
                results, lines_df, None,
                output_path=self.config.output_dir / f"backtest_{date.today()}.html"
            )

            return {
                "summary": results.summary(),
                "calibration": {k: v.to_dict() for k, v in analyzer.calibration_results.items()},
                "metrics": metrics.to_dict()
            }

        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            return {"error": str(e)}

    def _save_outputs(self, predictions: list[dict]):
        """Save pipeline outputs."""
        out_dir = self.config.output_dir

        # Predictions
        if predictions:
            pred_df = pd.DataFrame(predictions)
            pred_file = out_dir / f"predictions_{date.today()}.parquet"
            pred_df.to_parquet(pred_file)
            logger.info(f"Saved {len(predictions)} predictions to {pred_file}")

        # Models
        for stat, model in self.models.items():
            model.save(out_dir / f"model_{stat}.pkl")

        if self.factor_calibrator:
            self.factor_calibrator.save(out_dir / "factors.pkl")

        if self.prob_calibrator:
            self.prob_calibrator.save(out_dir / "calibrator.pkl")


# Convenience function
def run_pipeline(
    season: str = "2024-25",
    odds_provider: str = "sportsgameodds",
    odds_api_key: str = "",
    output_dir: str = "data/pipeline_output"
) -> dict:
    """Run pipeline with minimal config."""
    config = PipelineConfig(
        season=season,
        odds_provider=odds_provider,
        odds_api_key=odds_api_key,
        output_dir=Path(output_dir)
    )
    pipeline = DataPipeline(config)
    return pipeline.run_daily()
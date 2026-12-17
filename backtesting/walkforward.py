"""
Walk-Forward Validation for NBA Player Prop Models.

Implements time-series aware cross-validation:
- Train on games up to date T, validate on games at T+1
- Expanding window (more realistic than sliding for sports)
- Handles multiple stats (PTS, REB, AST, FG3M, PRA, PR, PA, RA)
- Produces per-game predictions for calibration analysis
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PredictionRecord:
    """Single prediction record for a player-game-stat."""
    game_date: pd.Timestamp
    player_id: int
    player_name: str
    team: str
    opponent: str
    is_home: bool
    stat: str
    line: float
    actual: float
    predicted: float
    prob_over: float
    prob_under: float
    model_name: str
    features: dict = field(default_factory=dict)

    def hit_over(self) -> bool:
        return self.actual > self.line

    def hit_under(self) -> bool:
        return self.actual < self.line

    def brier_score_over(self) -> float:
        """Brier score for OVER prediction."""
        return (self.prob_over - float(self.hit_over())) ** 2

    def brier_score_under(self) -> float:
        return (self.prob_under - float(self.hit_under())) ** 2

    def log_loss_over(self, eps: float = 1e-15) -> float:
        p = np.clip(self.prob_over, eps, 1 - eps)
        y = float(self.hit_over())
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    def to_dict(self) -> dict:
        return {
            "game_date": self.game_date.isoformat(),
            "player_id": self.player_id,
            "player_name": self.player_name,
            "team": self.team,
            "opponent": self.opponent,
            "is_home": self.is_home,
            "stat": self.stat,
            "line": self.line,
            "actual": self.actual,
            "predicted": self.predicted,
            "prob_over": self.prob_over,
            "prob_under": self.prob_under,
            "model_name": self.model_name,
            "features": self.features,
        }


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward validation."""
    season: str = "2024-25"
    stats: list[str] = field(default_factory=lambda: ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"])
    min_games_train: int = 200  # Minimum games before first prediction
    max_train_games: Optional[int] = None  # None = expanding window
    step_days: int = 1  # Re-train frequency (1 = daily)
    prediction_horizon_days: int = 1  # Predict next N days
    min_player_games: int = 5  # Min games for player to be in train set
    cache_dir: Path = Path("backtesting/cache")

    def __post_init__(self):
        self.cache_dir.mkdir(parents=True, exist_ok=True)


class WalkForwardValidator:
    """
    Walk-forward validator for NBA player prop models.

    Usage:
        validator = WalkForwardValidator(config)
        results = validator.run(model_fn, df_gamelogs, df_teams, lines_df)
    """

    def __init__(self, config: WalkForwardConfig):
        self.config = config
        self.predictions: list[PredictionRecord] = []
        self.train_dates: list[pd.Timestamp] = []
        self._cache: dict = {}

    def run(
        self,
        model_fn: Callable,
        df_gamelogs: pd.DataFrame,
        df_teams: pd.DataFrame,
        lines_df: pd.DataFrame,
        **model_kwargs
    ) -> "WalkForwardResults":
        """
        Execute walk-forward validation.

        Args:
            model_fn: Function(train_df, train_teams, **kwargs) -> fitted_model
                     fitted_model must have .predict(df) -> (pred, prob_over, prob_under)
            df_gamelogs: Full season gamelogs with GAME_DATE_DT, PLAYER_ID, stats
            df_teams: Team metrics (OFF_RATING, DEF_RATING, PACE, OPP_* stats)
            lines_df: Historical lines with columns [game_date, player_id, stat, line, ...]
            **model_kwargs: Passed to model_fn

        Returns:
            WalkForwardResults with all predictions and metrics
        """
        logger.info(f"Starting walk-forward validation for {self.config.season}")

        # Prepare data
        df_g = df_gamelogs.copy()
        df_g["GAME_DATE_DT"] = pd.to_datetime(df_g["GAME_DATE_DT"])
        df_g = df_g.sort_values("GAME_DATE_DT").reset_index(drop=True)

        lines = lines_df.copy()
        lines["game_date"] = pd.to_datetime(lines["game_date"])
        lines = lines.sort_values("game_date").reset_index(drop=True)

        # Get unique prediction dates
        pred_dates = lines["game_date"].unique()
        pred_dates = np.sort(pred_dates)

        # Filter to dates with enough training data
        valid_dates = []
        for d in pred_dates:
            train_cutoff = d - timedelta(days=1)
            train_size = len(df_g[df_g["GAME_DATE_DT"] <= train_cutoff])
            if train_size >= self.config.min_games_train:
                valid_dates.append(d)

        first_date = pd.Timestamp(valid_dates[0])
        last_date = pd.Timestamp(valid_dates[-1])
        logger.info(f"Valid prediction dates: {len(valid_dates)} (from {first_date.date()} to {last_date.date()})")

        # Pre-extract sorted date array for fast causal slicing (no leakage)
        gamelog_dates = df_g["GAME_DATE_DT"].values

        # Walk-forward loop
        last_train_date = None
        for i, pred_date in enumerate(valid_dates):
            pred_date_ts = pd.Timestamp(pred_date)
            # Check if we need to retrain
            if self.config.step_days == 1 or last_train_date is None or \
               (pred_date_ts - last_train_date).days >= self.config.step_days:

                train_cutoff = pred_date_ts - timedelta(days=1)
                train_df = df_g[df_g["GAME_DATE_DT"] <= train_cutoff].copy()

                if self.config.max_train_games and len(train_df) > self.config.max_train_games:
                    train_df = train_df.tail(self.config.max_train_games)

                # Filter players with enough games
                player_counts = train_df["PLAYER_ID"].value_counts()
                valid_players = player_counts[player_counts >= self.config.min_player_games].index
                train_df = train_df[train_df["PLAYER_ID"].isin(valid_players)]

                logger.info(f"[{i+1}/{len(valid_dates)}] {pred_date_ts.date()} | Training on {len(train_df)} games, {len(valid_players)} players")

                # Train model
                model = model_fn(train_df, df_teams, **model_kwargs)
                last_train_date = pred_date_ts

            # Always use up-to-date causal history strictly before pred_date (even between retrains)
            hist_end_idx = int(np.searchsorted(gamelog_dates, np.datetime64(pred_date_ts), side="left"))
            history_df = df_g.iloc[:hist_end_idx]

            # Predict for this date - USE BATCH PREDICTION
            day_lines = lines[lines["game_date"] == pred_date]
            day_games = df_g[df_g["GAME_DATE_DT"] == pred_date]
            n_lines = len(day_lines)
            logger.info(f"  Predicting {n_lines} lines for {pred_date_ts.date()}")

            # Batch prediction - much faster!
            if hasattr(model, 'predict_batch'):
                # Use optimized batch prediction with fresh causal history
                results = model.predict_batch(day_lines, history_df, pred_date_ts)

                # Process results
                for idx, (_, line_row) in enumerate(day_lines.iterrows()):
                    player_id = line_row["player_id"]
                    stat = line_row["stat"]
                    line_val = line_row["line"]
                    pred, prob_over, prob_under = results[idx]

                    # Get actual result
                    actual_row = day_games[
                        (day_games["PLAYER_ID"] == player_id) &
                        (day_games.get("stat_col", stat) == stat)
                    ]
                    if actual_row.empty:
                        actual_row = day_games[day_games["PLAYER_ID"] == player_id]

                    if actual_row.empty:
                        continue

                    actual_val = float(actual_row.iloc[0][stat])

                    # Get metadata
                    pinfo = actual_row.iloc[0]
                    team = pinfo.get("TEAM_NAME", pinfo.get("MATCHUP", "").split()[0])
                    opp = pinfo.get("OPP_ABBR", "")
                    is_home = pinfo.get("LOC", "") == "Local"

                    record = PredictionRecord(
                        game_date=pred_date,
                        player_id=player_id,
                        player_name=line_row.get("player_name", f"Player_{player_id}"),
                        team=team,
                        opponent=opp,
                        is_home=is_home,
                        stat=stat,
                        line=line_val,
                        actual=actual_val,
                        predicted=pred,
                        prob_over=prob_over,
                        prob_under=prob_under,
                        model_name=model.__class__.__name__,
                    )
                    self.predictions.append(record)
            else:
                # Fallback to single prediction for models without batch
                for idx, (_, line_row) in enumerate(day_lines.iterrows()):
                    if idx % 50 == 0 and idx > 0:
                        logger.info(f"    Processed {idx}/{n_lines} predictions")

                    player_id = line_row["player_id"]
                    stat = line_row["stat"]
                    line_val = line_row["line"]

                    # Get actual result
                    actual_row = day_games[
                        (day_games["PLAYER_ID"] == player_id) &
                        (day_games.get("stat_col", stat) == stat)
                    ]
                    if actual_row.empty:
                        actual_row = day_games[day_games["PLAYER_ID"] == player_id]

                    if actual_row.empty:
                        continue

                    actual_val = float(actual_row.iloc[0][stat])

                    player_hist = history_df[history_df["PLAYER_ID"] == player_id].copy()
                    if len(player_hist) < self.config.min_player_games:
                        continue

                    pred, prob_over, prob_under = model.predict(player_hist, line_row, df_teams)

                    pinfo = actual_row.iloc[0]
                    team = pinfo.get("TEAM_NAME", pinfo.get("MATCHUP", "").split()[0])
                    opp = pinfo.get("OPP_ABBR", "")
                    is_home = pinfo.get("LOC", "") == "Local"

                    record = PredictionRecord(
                        game_date=pred_date,
                        player_id=player_id,
                        player_name=line_row.get("player_name", f"Player_{player_id}"),
                        team=team,
                        opponent=opp,
                        is_home=is_home,
                        stat=stat,
                        line=line_val,
                        actual=actual_val,
                        predicted=pred,
                        prob_over=prob_over,
                        prob_under=prob_under,
                        model_name=model.__class__.__name__,
                    )
                    self.predictions.append(record)

            logger.info(f"  Completed {pred_date_ts.date()} with {len([p for p in self.predictions if p.game_date == pred_date])} predictions")

        return WalkForwardResults(self.predictions, self.config)

    def save_predictions(self, filepath: Path):
        """Save predictions to JSONL for later analysis."""
        with open(filepath, "w") as f:
            for p in self.predictions:
                f.write(json.dumps(p.to_dict()) + "\n")
        logger.info(f"Saved {len(self.predictions)} predictions to {filepath}")

    def load_predictions(self, filepath: Path):
        """Load predictions from JSONL."""
        self.predictions = []
        with open(filepath) as f:
            for line in f:
                d = json.loads(line)
                d["game_date"] = pd.Timestamp(d["game_date"])
                self.predictions.append(PredictionRecord(**d))
        logger.info(f"Loaded {len(self.predictions)} predictions from {filepath}")


@dataclass
class WalkForwardResults:
    """Results container for walk-forward validation."""
    predictions: list[PredictionRecord]
    config: WalkForwardConfig

    def to_dataframe(self) -> pd.DataFrame:
        """Convert predictions to DataFrame for analysis."""
        rows = []
        for p in self.predictions:
            rows.append({
                "game_date": p.game_date,
                "player_id": p.player_id,
                "player_name": p.player_name,
                "team": p.team,
                "opponent": p.opponent,
                "is_home": p.is_home,
                "stat": p.stat,
                "line": p.line,
                "actual": p.actual,
                "predicted": p.predicted,
                "prob_over": p.prob_over,
                "prob_under": p.prob_under,
                "hit_over": p.hit_over(),
                "hit_under": p.hit_under(),
                "brier_over": p.brier_score_over(),
                "brier_under": p.brier_score_under(),
                "log_loss_over": p.log_loss_over(),
                "model": p.model_name,
            })
        return pd.DataFrame(rows)

    def filter(self, **kwargs) -> "WalkForwardResults":
        """Filter predictions by criteria."""
        df = self.to_dataframe()
        for k, v in kwargs.items():
            if isinstance(v, (list, tuple, set)):
                df = df[df[k].isin(v)]
            else:
                df = df[df[k] == v]
        # Reconstruct (simplified)
        return self

    def summary(self) -> dict:
        """Quick summary statistics."""
        df = self.to_dataframe()
        if df.empty:
            return {"error": "No predictions"}

        return {
            "total_predictions": len(df),
            "date_range": f"{pd.Timestamp(df['game_date'].min()).date()} to {pd.Timestamp(df['game_date'].max()).date()}",
            "stats_covered": df["stat"].unique().tolist(),
            "unique_players": df["player_id"].nunique(),
            "mean_brier_over": df["brier_over"].mean(),
            "mean_brier_under": df["brier_under"].mean(),
            "mean_log_loss_over": df["log_loss_over"].mean(),
            "hit_rate_over": df["hit_over"].mean(),
            "hit_rate_under": df["hit_under"].mean(),
            "mae": (df["actual"] - df["predicted"]).abs().mean(),
            "rmse": np.sqrt(((df["actual"] - df["predicted"]) ** 2).mean()),
            "bias": (df["predicted"] - df["actual"]).mean(),
        }
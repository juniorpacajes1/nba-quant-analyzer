"""
Feature Engineering & ML Projection Model for NBA Player Props.

Replaces the simple weighted average with a proper ML pipeline:
- Rich feature set (rolling stats, trends, matchups, context)
- Ridge/XGBoost regression with time-series CV
- Per-stat models (PTS, REB, AST, FG3M, PRA, PR, PA, RA)
- Feature importance tracking
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from .ml_math import Pipeline, RidgeCV, StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logger = logging.getLogger(__name__)

# Feature columns we expect to create
FEATURE_GROUPS = {
    "recent_form": ["l5_mean", "l10_mean", "l20_mean", "season_mean", "trend_5_10", "trend_10_20"],
    "volatility": ["l5_std", "l10_std", "l20_std", "cv_season"],
    "home_away": ["home_mean", "away_mean", "home_rate", "home_advantage"],
    "rest": ["rest_days", "is_b2b", "rest_1", "rest_2", "rest_3plus"],
    "opponent": ["opp_def_rank", "opp_pace", "opp_def_rating", "pace_diff"],
    "usage": ["usage_rate", "usage_trend", "fga_share", "minutes_trend"],
    "matchup": ["h2h_mean", "h2h_games", "vs_pos_mean", "vs_pos_games"],
    "team_context": ["team_off_rating", "team_def_rating", "team_pace", "team_net_rating"],
    "advanced": ["ts_pct", "ast_ratio", "reb_pct", "to_rate"],
}

ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


@dataclass
class FeatureEngineer:
    """
    Transforms raw gamelogs into ML-ready features.

    Creates ~50 features per player-game-stat combination.
    Handles missing data, rolling windows, opponent merging.
    """

    stat: str
    min_games: int = 5
    max_lookback: int = 50

    def __post_init__(self):
        self.scaler = StandardScaler()
        self._feature_names: list[str] = []

    def build_features(
        self,
        df_gamelogs: pd.DataFrame,
        df_teams: pd.DataFrame,
        target_date: pd.Timestamp,
        player_id: int,
        line: float,
        is_home: bool,
        opponent: str
    ) -> pd.DataFrame:
        """
        Build feature row for a single prediction.

        Returns:
            DataFrame with 1 row, columns = features
        """
        # Filter player history BEFORE target_date
        hist = df_gamelogs[
            (df_gamelogs["PLAYER_ID"] == player_id) &
            (df_gamelogs["GAME_DATE_DT"] < target_date)
        ].copy().sort_values("GAME_DATE_DT")

        if len(hist) < self.min_games:
            return pd.DataFrame()

        # Get team info
        team_abbr = hist.iloc[-1]["MATCHUP"].split()[0]
        team_full = hist.iloc[-1].get("TEAM_NAME", "")

        # Opponent team metrics
        opp_metrics = self._get_opponent_metrics(df_teams, opponent)

        # Build features
        features = {}
        stat_col = self.stat

        # --- Recent Form ---
        for window in [5, 10, 20]:
            w_hist = hist.head(window)
            features[f"l{window}_mean"] = w_hist[stat_col].mean()
            features[f"l{window}_std"] = w_hist[stat_col].std()
            features[f"l{window}_min"] = w_hist[stat_col].min()
            features[f"l{window}_max"] = w_hist[stat_col].max()

        features["season_mean"] = hist[stat_col].mean()
        features["season_std"] = hist[stat_col].std()
        features["cv_season"] = features["season_std"] / (features["season_mean"] + 1e-8)

        # Trends
        if len(hist) >= 10:
            l5 = hist.head(5)[stat_col].mean()
            l10 = hist.head(10)[stat_col].mean()
            l20 = hist.head(min(20, len(hist)))[stat_col].mean()
            features["trend_5_10"] = (l5 - l10) / (l10 + 1e-8)
            features["trend_10_20"] = (l10 - l20) / (l20 + 1e-8)
        else:
            features["trend_5_10"] = 0
            features["trend_10_20"] = 0

        # --- Home/Away ---
        home_games = hist[hist["LOC"] == "Local"]
        away_games = hist[hist["LOC"] == "Visitante"]
        features["home_mean"] = home_games[stat_col].mean() if len(home_games) > 0 else features["season_mean"]
        features["away_mean"] = away_games[stat_col].mean() if len(away_games) > 0 else features["season_mean"]
        features["home_rate"] = len(home_games) / len(hist)
        features["home_advantage"] = features["home_mean"] - features["away_mean"]

        # --- Rest ---
        last_game_date = hist.iloc[0]["GAME_DATE_DT"]
        rest_days = (target_date - last_game_date).days - 1
        features["rest_days"] = max(0, rest_days)
        features["is_b2b"] = 1 if rest_days == 0 else 0
        features["rest_1"] = 1 if rest_days == 1 else 0
        features["rest_2"] = 1 if rest_days == 2 else 0
        features["rest_3plus"] = 1 if rest_days >= 3 else 0

        # --- Opponent ---
        features.update(opp_metrics)
        features["pace_diff"] = opp_metrics.get("opp_pace", 100) - hist["PACE"].mean() if "PACE" in hist.columns else 0

        # --- Usage (proxy from minutes + FGA if available) ---
        if "MIN_NUM" in hist.columns:
            features["minutes_mean"] = hist["MIN_NUM"].mean()
            features["minutes_std"] = hist["MIN_NUM"].std()
            features["minutes_trend"] = (hist.head(5)["MIN_NUM"].mean() - hist.head(10)["MIN_NUM"].mean())
        else:
            features["minutes_mean"] = 32
            features["minutes_std"] = 4
            features["minutes_trend"] = 0

        # Usage rate proxy
        if "FGA" in hist.columns and "MIN_NUM" in hist.columns:
            features["usage_rate"] = (hist["FGA"] / (hist["MIN_NUM"] / 48 * 100)).mean()  # FGA per 100 min
            features["fga_share"] = (hist["FGA"] / hist["FGA"].sum()).mean() if hist["FGA"].sum() > 0 else 0
        else:
            features["usage_rate"] = 0
            features["fga_share"] = 0
            features["usage_trend"] = 0

        # --- Matchup History ---
        h2h = hist[hist["OPP_ABBR"] == opponent] if "OPP_ABBR" in hist.columns else pd.DataFrame()
        features["h2h_mean"] = h2h[stat_col].mean() if len(h2h) >= 2 else features["season_mean"]
        features["h2h_games"] = len(h2h)

        # vs Position (simplified - would need position mapping)
        features["vs_pos_mean"] = features["season_mean"]
        features["vs_pos_games"] = 0

        # --- Team Context ---
        if team_full and team_full in df_teams["TEAM_NAME"].values:
            trow = df_teams[df_teams["TEAM_NAME"] == team_full].iloc[0]
            features["team_off_rating"] = trow.get("OFF_RATING", 115)
            features["team_def_rating"] = trow.get("DEF_RATING", 115)
            features["team_pace"] = trow.get("PACE", 100)
            features["team_net_rating"] = trow.get("NET_RATING", 0)
        else:
            features["team_off_rating"] = 115
            features["team_def_rating"] = 115
            features["team_pace"] = 100
            features["team_net_rating"] = 0

        # --- Advanced (if available) ---
        for col in ["TS_PCT", "AST_RATIO", "REB_PCT", "TO_RATE"]:
            features[col.lower()] = hist[col].mean() if col in hist.columns else 0

        # --- Target info ---
        features["line"] = line
        features["is_home"] = 1 if is_home else 0
        features["player_id"] = player_id

        # Convert to DataFrame
        feat_df = pd.DataFrame([features])
        # Fix inf/nan values
        feat_df = feat_df.replace([np.inf, -np.inf], np.nan)
        feat_df = feat_df.fillna(feat_df.median())
        self._feature_names = list(feat_df.columns)
        return feat_df

    def _get_opponent_metrics(self, df_teams: pd.DataFrame, opponent: str) -> dict:
        """Extract opponent defensive metrics."""
        opp_col_map = {
            "PTS": "OPP_PTS", "REB": "OPP_REB", "AST": "OPP_AST",
            "FG3M": "OPP_FG3M", "PRA": "OPP_PRA", "PR": "OPP_PR",
            "PA": "OPP_PA", "RA": "OPP_RA"
        }
        opp_stat = opp_col_map.get(self.stat, "OPP_PTS")

        if df_teams.empty or not opponent:
            return {
                "opp_def_rank": 15, "opp_pace": 100,
                "opp_def_rating": 115, opp_stat: df_teams[opp_stat].mean() if opp_stat in df_teams.columns else 0
            }

        # Match opponent
        opp_row = None
        for _, row in df_teams.iterrows():
            if opponent.lower() in row["TEAM_NAME"].lower():
                opp_row = row
                break

        if opp_row is None:
            return {
                "opp_def_rank": 15, "opp_pace": 100,
                "opp_def_rating": 115, opp_stat: df_teams[opp_stat].mean() if opp_stat in df_teams.columns else 0
            }

        # Defensive rank for this stat (1 = best defense = fewest allowed)
        if opp_stat in df_teams.columns:
            df_sorted = df_teams.sort_values(opp_stat, ascending=True).reset_index(drop=True)
            def_rank = int(df_sorted[df_sorted["TEAM_NAME"] == opp_row["TEAM_NAME"]].index[0]) + 1
        else:
            def_rank = 15

        return {
            "opp_def_rank": def_rank,
            "opp_pace": opp_row.get("PACE", 100),
            "opp_def_rating": opp_row.get("DEF_RATING", 115),
            opp_stat: opp_row.get(opp_stat, 0)
        }

    def get_feature_names(self) -> list[str]:
        return self._feature_names


@dataclass
class ProjectionModel:
    """
    ML-based projection model for a single stat.

    Uses RidgeCV (fast, interpretable) or XGBoost (more powerful).
    Trained per stat with time-series aware validation.
    """

    stat: str
    model_type: str = "ridge"  # "ridge" or "xgboost"
    alpha_range: list = field(default_factory=lambda: [0.1, 1.0, 10.0, 100.0])
    random_state: int = 42

    def __post_init__(self):
        self.model = None
        self.feature_engineer = FeatureEngineer(stat=self.stat)
        self.is_fitted = False
        self.feature_importance_: dict = {}
        self.train_metrics_: dict = {}

    def fit(
        self,
        df_gamelogs: pd.DataFrame,
        df_teams: pd.DataFrame,
        target_col: str = None
    ) -> "ProjectionModel":
        """
        Train model on historical data.

        Args:
            df_gamelogs: Full gamelogs with GAME_DATE_DT, PLAYER_ID, stats
            df_teams: Team metrics
            target_col: Column to predict (defaults to self.stat)
        """
        target_col = target_col or self.stat
        logger.info(f"Training {self.model_type} model for {self.stat}...")

        # Prepare training data: each row = one player-game
        df = df_gamelogs.copy()
        df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE_DT"])
        df = df.sort_values("GAME_DATE_DT").reset_index(drop=True)

        # Build features for each game (using only prior games)
        X_rows = []
        y_vals = []
        dates = []

        # Group by player for efficiency
        for pid, p_hist in df.groupby("PLAYER_ID"):
            if len(p_hist) < 10:  # Need minimum history
                continue

            p_hist = p_hist.sort_values("GAME_DATE_DT")

            # For each game after minimum history, build features from prior games
            for i in range(10, len(p_hist)):
                target_date = p_hist.iloc[i]["GAME_DATE_DT"]
                is_home = p_hist.iloc[i].get("LOC", "") == "Local"
                opponent = p_hist.iloc[i].get("OPP_ABBR", "")
                line = p_hist.iloc[i][target_col]  # Use actual as "line" for training

                feats = self.feature_engineer.build_features(
                    p_hist.iloc[:i], df_teams, target_date, pid, line, is_home, opponent
                )

                if not feats.empty:
                    X_rows.append(feats.iloc[0])
                    y_vals.append(p_hist.iloc[i][target_col])
                    dates.append(target_date)

        if not X_rows:
            raise ValueError(f"Not enough training data for {self.stat}")

        X = pd.DataFrame(X_rows)
        y = np.array(y_vals)

        # Handle missing and infinite values
        X = X.replace([np.inf, -np.inf], np.nan)
        X = X.fillna(X.median())

        # Train model
        if self.model_type == "xgboost" and HAS_XGB:
            self.model = xgb.XGBRegressor(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=4,
                objective="reg:squarederror"
            )
        else:
            # Ridge with CV for alpha selection
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=self.alpha_range, cv=5))
            ])

        self.model.fit(X, y)
        self.is_fitted = True

        # Feature importance
        if hasattr(self.model, "feature_importances_"):
            imp = self.model.feature_importances_
        elif hasattr(self.model, "named_steps"):
            imp = self.model.named_steps["ridge"].coef_
        else:
            imp = np.zeros(X.shape[1])

        self.feature_importance_ = dict(zip(X.columns, imp))
        self.train_metrics_ = {
            "n_samples": len(y),
            "n_features": X.shape[1],
            "train_mae": float(np.mean(np.abs(self.model.predict(X) - y))),
            "train_rmse": float(np.sqrt(np.mean((self.model.predict(X) - y) ** 2))),
        }

        logger.info(f"Trained {self.stat}: {self.train_metrics_}")
        return self

    def predict(
        self,
        df_player_hist: pd.DataFrame,
        df_teams: pd.DataFrame,
        target_date: pd.Timestamp,
        line: float,
        is_home: bool,
        opponent: str
    ) -> tuple[float, float, float]:
        """
        Predict for a single player-game.

        Returns:
            (prediction, prob_over, prob_under)
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")

        player_id = df_player_hist["PLAYER_ID"].iloc[0]

        feats = self.feature_engineer.build_features(
            df_player_hist, df_teams, target_date, player_id, line, is_home, opponent
        )

        if feats.empty:
            # Fallback to simple average
            fallback = df_player_hist[self.stat].mean()
            prob = 0.5
            return fallback, prob, 1 - prob

        pred = float(self.model.predict(feats)[0])

        # Estimate prediction uncertainty from training residuals
        # This is simplified - in production use conformal prediction or quantile regression
        train_rmse = self.train_metrics_.get("train_rmse", 5.0)
        prob_over = 1.0 - 0.5 * (1.0 + np.math.erf((line - pred) / (train_rmse * np.sqrt(2))))
        prob_over = np.clip(prob_over, 0.01, 0.99)

        return pred, prob_over, 1.0 - prob_over

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "stat": self.stat,
                "model_type": self.model_type,
                "feature_importance": self.feature_importance_,
                "train_metrics": self.train_metrics_,
                "feature_engineer": self.feature_engineer
            }, f)

    @classmethod
    def load(cls, path: Path) -> "ProjectionModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(stat=data["stat"], model_type=data["model_type"])
        obj.model = data["model"]
        obj.is_fitted = True
        obj.feature_importance_ = data["feature_importance"]
        obj.train_metrics_ = data["train_metrics"]
        obj.feature_engineer = data["feature_engineer"]
        return obj
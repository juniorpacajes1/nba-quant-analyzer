"""
Fast Projection Model - Optimized for Speed.

Key optimizations:
- Vectorized feature engineering (no per-game loops)
- Single training pass per stat
- Pre-computed rolling stats
- Efficient prediction
"""

from __future__ import annotations

import logging
import math
import pickle
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .ml_math import Pipeline, RidgeCV, StandardScaler

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logger = logging.getLogger(__name__)


@dataclass
class FastProjectionModel:
    """
    Fast ML projection model - trains once, predicts fast.

    Features computed vectorized per player, then model trained on all player-games.
    """
    stat: str
    model_type: str = "ridge"
    alpha_range: list = field(default_factory=lambda: [0.1, 1.0, 10.0, 100.0])
    random_state: int = 42
    min_games: int = 10

    def __post_init__(self):
        self.model = None
        self.is_fitted = False
        self.feature_names_: list = []
        self.train_metrics_: dict = {}

    def _compute_player_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all features vectorized per player.

        Returns DataFrame with one row per player-game, ready for training.
        """
        stat = self.stat
        df = df.copy()
        # Handle both GAME_DATE_DT (from run_backtest) and GAME_DATE (raw NBA API)
        date_col = "GAME_DATE_DT" if "GAME_DATE_DT" in df.columns else "GAME_DATE"
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(["PLAYER_ID", date_col]).reset_index(drop=True)

        # Only keep players with enough games
        player_counts = df["PLAYER_ID"].value_counts()
        valid_players = player_counts[player_counts >= self.min_games].index
        df = df[df["PLAYER_ID"].isin(valid_players)].copy()

        if df.empty:
            return pd.DataFrame()

        # --- Vectorized rolling features per player ---
        # Shift by 1 so we only use prior games
        grouped = df.groupby("PLAYER_ID")[stat]

        # Rolling means
        for window in [5, 10, 20]:
            df[f"l{window}_mean"] = grouped.transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
            df[f"l{window}_std"] = grouped.transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())

        # Season mean/std (expanding)
        df["season_mean"] = grouped.transform(lambda x: x.shift(1).expanding().mean())
        df["season_std"] = grouped.transform(lambda x: x.shift(1).expanding().std())
        df["cv_season"] = df["season_std"] / (df["season_mean"] + 1e-8)

        # Trends
        df["trend_5_10"] = (df["l5_mean"] - df["l10_mean"]) / (df["l10_mean"] + 1e-8)
        df["trend_10_20"] = (df["l10_mean"] - df["l20_mean"]) / (df["l20_mean"] + 1e-8)

        # --- Home/Away ---
        # Handle both LOC (processed data) and MATCHUP (raw NBA API) columns
        if "LOC" in df.columns:
            df["is_home"] = (df["LOC"] == "Local").astype(int)
            home_mask = df["LOC"] == "Local"
            away_mask = df["LOC"] == "Visitante"
        elif "MATCHUP" in df.columns:
            # MATCHUP format: "LAL @ BOS" (away) or "LAL vs BOS" (home)
            df["is_home"] = df["MATCHUP"].str.contains(" vs ").astype(int)
            home_mask = df["MATCHUP"].str.contains(" vs ")
            away_mask = df["MATCHUP"].str.contains(" @ ")
        else:
            # Default: assume home/away is in MATCHUP-like column or skip
            df["is_home"] = 0
            home_mask = pd.Series(False, index=df.index)
            away_mask = pd.Series(False, index=df.index)

        df["home_mean"] = df.groupby("PLAYER_ID")[stat].transform(
            lambda x: x.where(home_mask.loc[x.index]).shift(1).expanding().mean()
        )
        df["away_mean"] = df.groupby("PLAYER_ID")[stat].transform(
            lambda x: x.where(away_mask.loc[x.index]).shift(1).expanding().mean()
        )
        df["home_rate"] = df.groupby("PLAYER_ID")["is_home"].transform(
            lambda x: x.shift(1).expanding().mean()
        )
        df["home_advantage"] = df["home_mean"] - df["away_mean"]

        # --- Rest (long gaps > 45 days such as offseason/injury return reset to neutral 3 days) ---
        raw_rest = df.groupby("PLAYER_ID")[date_col].transform(
            lambda x: (x - x.shift(1)).dt.days - 1
        )
        df["rest_days"] = raw_rest.where(raw_rest <= 45, 3).fillna(3).clip(0, 10)
        df["is_b2b"] = (df["rest_days"] == 0).astype(int)
        df["rest_1"] = (df["rest_days"] == 1).astype(int)
        df["rest_2"] = (df["rest_days"] == 2).astype(int)
        df["rest_3plus"] = (df["rest_days"] >= 3).astype(int)

        # --- Minutes/Usage ---
        if "MIN_NUM" in df.columns:
            min_grouped = df.groupby("PLAYER_ID")["MIN_NUM"]
            df["minutes_mean"] = min_grouped.transform(lambda x: x.shift(1).expanding().mean())
            df["minutes_std"] = min_grouped.transform(lambda x: x.shift(1).expanding().std())
            df["minutes_trend"] = min_grouped.transform(lambda x: x.shift(1).rolling(5).mean() - x.shift(1).rolling(10).mean())
        else:
            df["minutes_mean"] = 32
            df["minutes_std"] = 4
            df["minutes_trend"] = 0

        # Usage proxy (guard against 0-minute games to avoid inf contaminating expanding mean)
        if "FGA" in df.columns and "MIN_NUM" in df.columns:
            min_safe = df["MIN_NUM"].where(df["MIN_NUM"] > 0, np.nan)
            df["usage_rate"] = df["FGA"] / (min_safe / 48.0 * 100.0)
            df["usage_rate"] = df.groupby("PLAYER_ID")["usage_rate"].transform(lambda x: x.shift(1).expanding().mean())
            df["fga_share"] = df.groupby("PLAYER_ID")["FGA"].transform(
                lambda x: x.shift(1) / (x.shift(1).expanding().sum() + 1e-8)
            )
        else:
            df["usage_rate"] = 0
            df["fga_share"] = 0

        # --- Opponent (simplified - would need merge with team stats) ---
        # Placeholder - in production, merge with df_teams for opp_def_rank, pace, etc.
        df["opp_def_rank"] = 15
        df["opp_pace"] = 100
        df["opp_def_rating"] = 115

        # --- Team context (placeholder) ---
        df["team_off_rating"] = 115
        df["team_def_rating"] = 115
        df["team_pace"] = 100
        df["team_net_rating"] = 0

        # --- Advanced (if available) ---
        for col in ["TS_PCT", "AST_RATIO", "REB_PCT", "TO_RATE"]:
            if col in df.columns:
                df[col.lower()] = df.groupby("PLAYER_ID")[col].transform(lambda x: x.shift(1).expanding().mean())
            else:
                df[col.lower()] = 0

        # Target
        df["target"] = df[stat]

        # Drop rows where we don't have enough history (first N games per player)
        # We need at least min_games prior games
        game_num = df.groupby("PLAYER_ID").cumcount()
        df = df[game_num >= self.min_games].copy()

        # Select feature columns - EXCLUDE all current-game box score stats to prevent leakage
        # Only keep engineered features (rolling, expanding, home/away, rest, minutes, usage, opponent, team, advanced)
        exclude_cols = {
            "target", "PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "GAME_DATE_DT",
            "MATCHUP", "WL", "MIN", "PTS", "REB", "AST", "FG3M",
            "PRA", "PR", "PA", "RA", "LOC", "OPP_ABBR", "TEAM_NAME",
            # Raw box score stats (current game) - MUST EXCLUDE to prevent leakage
            "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "SEASON_ID",
            "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT",
            "FTM", "FTA", "FT_PCT", "OREB", "DREB", "STL", "BLK",
            "TOV", "PF", "PLUS_MINUS", "FANTASY_PTS", "VIDEO_AVAILABLE",
            "MIN", "MIN_NUM",  # Current game minutes
            # Team-level current game stats
            "W", "L", "GP",
        }
        feature_cols = [c for c in df.columns if c not in exclude_cols and not c.startswith("Unnamed")]
        # Ensure all feature columns are numeric
        feature_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

        self.feature_names_ = feature_cols

        # Clean
        X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
        y = df["target"].values

        # Return meta columns with correct names based on what's available
        meta_cols = ["PLAYER_ID"]
        if date_col in df.columns:
            meta_cols.append(date_col)
        if "LOC" in df.columns:
            meta_cols.append("LOC")
        elif "MATCHUP" in df.columns:
            meta_cols.append("MATCHUP")
        if "OPP_ABBR" in df.columns:
            meta_cols.append("OPP_ABBR")
        elif "OPP" in df.columns:
            meta_cols.append("OPP")

        return X, y, df[meta_cols].reset_index(drop=True)

    def fit(self, df_gamelogs: pd.DataFrame, df_teams: pd.DataFrame) -> "FastProjectionModel":
        """Train model on all historical data."""
        logger.info(f"Training fast {self.model_type} model for {self.stat}...")

        X, y, _ = self._compute_player_features(df_gamelogs)

        if X.empty:
            raise ValueError(f"Not enough training data for {self.stat}")

        # Train
        if self.model_type == "xgboost" and HAS_XGB:
            self.model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=4,
                objective="reg:squarederror"
            )
        else:
            self.model = Pipeline([
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=self.alpha_range, cv=3))
            ])

        self.model.fit(X, y)
        self.is_fitted = True

        # Metrics
        preds = self.model.predict(X)
        self.train_metrics_ = {
            "n_samples": len(y),
            "n_features": X.shape[1],
            "train_mae": float(np.mean(np.abs(preds - y))),
            "train_rmse": float(np.sqrt(np.mean((preds - y) ** 2))),
            "train_bias": float(np.mean(preds - y)),
        }

        logger.info(f"  Trained {self.stat}: {self.train_metrics_}")
        return self

    def extract_latest_features(
        self,
        df_player_hist: pd.DataFrame,
        target_date: pd.Timestamp,
        is_home: bool,
    ) -> dict:
        """
        Build a single feature dict matching _compute_player_features() exactly.
        Uses full player history for expanding features and tail(window) for rolling features.
        """
        stat = self.stat
        date_col = "GAME_DATE_DT" if "GAME_DATE_DT" in df_player_hist.columns else "GAME_DATE"

        # Sort full player history chronologically (oldest first) to match expanding() in training
        if not df_player_hist[date_col].is_monotonic_increasing:
            hist = df_player_hist.sort_values(date_col)
        else:
            hist = df_player_hist

        stat_vals = hist[stat]
        feats = {}

        # Rolling means/stds over most recent games
        for window in [5, 10, 20]:
            w_data = stat_vals.tail(window)
            feats[f"l{window}_mean"] = float(w_data.mean())
            feats[f"l{window}_std"] = float(w_data.std()) if len(w_data) > 1 else 0.0

        # Expanding season/career mean/std over full prior history (matches training expanding())
        season_mean = float(stat_vals.mean())
        season_std = float(stat_vals.std()) if len(stat_vals) > 1 else 0.0
        feats["season_mean"] = season_mean
        feats["season_std"] = season_std
        feats["cv_season"] = season_std / (season_mean + 1e-8)

        # Trends
        l5 = feats["l5_mean"]
        l10 = feats["l10_mean"]
        l20 = feats["l20_mean"]
        feats["trend_5_10"] = (l5 - l10) / (l10 + 1e-8)
        feats["trend_10_20"] = (l10 - l20) / (l20 + 1e-8)

        # Home/Away (support both LOC and MATCHUP)
        if "LOC" in hist.columns:
            home_mask = hist["LOC"] == "Local"
            away_mask = hist["LOC"] == "Visitante"
        elif "MATCHUP" in hist.columns:
            home_mask = hist["MATCHUP"].str.contains(" vs ", na=False)
            away_mask = hist["MATCHUP"].str.contains(" @ ", na=False)
        else:
            home_mask = pd.Series(False, index=hist.index)
            away_mask = pd.Series(False, index=hist.index)

        home_vals = stat_vals[home_mask]
        away_vals = stat_vals[away_mask]
        feats["home_mean"] = float(home_vals.mean()) if len(home_vals) > 0 else season_mean
        feats["away_mean"] = float(away_vals.mean()) if len(away_vals) > 0 else season_mean
        feats["home_rate"] = float(home_mask.mean()) if len(hist) > 0 else 0.5
        feats["home_advantage"] = feats["home_mean"] - feats["away_mean"]
        feats["is_home"] = 1 if is_home else 0

        # Rest days — long gaps > 45 days (offseason/long injury) reset to neutral 3 days, else clip [0, 10]
        last_date = pd.Timestamp(hist.iloc[-1][date_col])
        raw_rest = int((pd.Timestamp(target_date) - last_date).days) - 1
        if raw_rest > 45:
            rest = 3
        else:
            rest = min(max(0, raw_rest), 10)
        feats["rest_days"] = rest
        feats["is_b2b"] = 1 if rest == 0 else 0
        feats["rest_1"] = 1 if rest == 1 else 0
        feats["rest_2"] = 1 if rest == 2 else 0
        feats["rest_3plus"] = 1 if rest >= 3 else 0

        # Minutes
        if "MIN_NUM" in hist.columns:
            min_vals = hist["MIN_NUM"]
            feats["minutes_mean"] = float(min_vals.mean())
            feats["minutes_std"] = float(min_vals.std()) if len(min_vals) > 1 else 0.0
            feats["minutes_trend"] = float(min_vals.tail(5).mean() - min_vals.tail(10).mean())
        else:
            feats["minutes_mean"] = 32.0
            feats["minutes_std"] = 4.0
            feats["minutes_trend"] = 0.0

        # Usage (guard against MIN_NUM == 0 and align fga_share with training)
        if "FGA" in hist.columns and "MIN_NUM" in hist.columns:
            min_safe = hist["MIN_NUM"].where(hist["MIN_NUM"] > 0, np.nan)
            usage_series = hist["FGA"] / (min_safe / 48.0 * 100.0)
            usage_mean = usage_series.mean()
            feats["usage_rate"] = float(usage_mean) if pd.notna(usage_mean) else 0.0
            fga_sum = float(hist["FGA"].sum())
            feats["fga_share"] = float(hist["FGA"].iloc[-1] / (fga_sum + 1e-8)) if fga_sum > 0 else 0.0
        else:
            feats["usage_rate"] = 0.0
            feats["fga_share"] = 0.0

        # Opponent & team placeholders (matching training)
        feats["opp_def_rank"] = 15
        feats["opp_pace"] = 100
        feats["opp_def_rating"] = 115
        feats["team_off_rating"] = 115
        feats["team_def_rating"] = 115
        feats["team_pace"] = 100
        feats["team_net_rating"] = 0

        # Advanced
        for col in ["TS_PCT", "AST_RATIO", "REB_PCT", "TO_RATE"]:
            feats[col.lower()] = float(hist[col].mean()) if col in hist.columns else 0.0

        for fname in self.feature_names_:
            if fname not in feats:
                feats[fname] = 0.0

        return feats

    def predict_from_features(self, feats_list: list[dict]) -> np.ndarray:
        """Vectorized prediction for a batch of feature dicts."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")
        if not feats_list:
            return np.array([], dtype=float)
        X = pd.DataFrame(feats_list, columns=self.feature_names_)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        preds = self.model.predict(X)
        return np.maximum(0.0, preds.astype(float))

    def predict_latest(
        self,
        df_player_hist: pd.DataFrame,
        df_teams: pd.DataFrame,
        target_date: pd.Timestamp,
        line: float,
        is_home: bool,
        opponent: str
    ) -> tuple[float, float, float]:
        """Predict for a single player's next game."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        feats = self.extract_latest_features(df_player_hist, target_date, is_home)
        pred = float(self.predict_from_features([feats])[0])

        # Estimate probability (using training RMSE as uncertainty)
        train_rmse = max(float(self.train_metrics_.get("train_rmse", 5.0)), 1e-3)
        prob_over = 1.0 - 0.5 * (1.0 + math.erf((line - pred) / (train_rmse * math.sqrt(2))))
        prob_over = float(np.clip(prob_over, 0.01, 0.99))

        return pred, prob_over, 1.0 - prob_over

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "stat": self.stat,
                "model_type": self.model_type,
                "feature_names": self.feature_names_,
                "train_metrics": self.train_metrics_,
                "min_games": self.min_games,
            }, f)

    @classmethod
    def load(cls, path: Path) -> "FastProjectionModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(stat=data["stat"], model_type=data["model_type"], min_games=data["min_games"])
        obj.model = data["model"]
        obj.feature_names_ = data["feature_names"]
        obj.train_metrics_ = data["train_metrics"]
        obj.is_fitted = True
        return obj
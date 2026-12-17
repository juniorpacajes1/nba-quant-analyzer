"""
Empirically Calibrated Contextual Factors.

Replaces hardcoded multipliers (0.5, 0.75, 0.96) with coefficients
estimated from historical data using regression.

Factors modeled:
- Home/Away advantage (per stat)
- Opponent defensive strength (per stat)
- Pace adjustment
- Rest days / B2B fatigue
- Usage boost when teammate out
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from .ml_math import RidgeCV, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class FactorCoefficients:
    """Calibrated factor coefficients for a specific stat."""
    stat: str
    # Home/Away
    home_advantage: float = 0.0  # Additive points at home
    # Opponent defense (per rank position)
    opp_def_rank_coef: float = 0.0  # Points per rank (1=best defense)
    # Pace
    pace_coef: float = 0.0  # Points per pace unit above league avg
    # Rest
    rest_days_coef: float = 0.0  # Points per rest day (0,1,2,3+)
    b2b_penalty: float = 0.0  # Additive penalty for B2B
    # Usage
    usage_boost_coef: float = 0.0  # Points per 1% usage increase
    # Intercept (baseline adjustment)
    intercept: float = 0.0
    # Model quality
    r2: float = 0.0
    n_samples: int = 0

    def to_dict(self) -> dict:
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict) -> "FactorCoefficients":
        return cls(**{k: v for k, v in d.items() if k in cls.__annotations__})


class FactorCalibrator:
    """
    Calibrates contextual factors from historical data.

    Model: actual - baseline_projection = sum(factors) + noise

    Where baseline_projection = weighted recent average (L5/L10/Season)
    """

    def __init__(self, stats: list[str] = None):
        self.stats = stats or ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]
        self.coefficients: dict[str, FactorCoefficients] = {}

    def calibrate(
        self,
        df_gamelogs: pd.DataFrame,
        df_teams: pd.DataFrame,
        min_games: int = 20
    ) -> dict[str, FactorCoefficients]:
        """
        Estimate factor coefficients for all stats using VECTORIZED operations.

        Uses ridge regression on residuals:
        residual = actual - baseline_projection
        """
        logger.info("Calibrating contextual factors (vectorized)...")

        df = df_gamelogs.copy()

        # Standardize column names from raw NBA API
        if "GAME_DATE" in df.columns:
            df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"])
        elif "GAME_DATE_DT" in df.columns:
            df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE_DT"])
        else:
            raise ValueError("No GAME_DATE column found in gamelogs")

        # Derive home/away and opponent from MATCHUP (e.g., "BOS vs. NYK" or "LAL @ GSW")
        if "MATCHUP" in df.columns:
            df["is_home"] = df["MATCHUP"].str.contains("vs\\.").astype(int)
            # Extract opponent abbreviation
            def extract_opp(matchup):
                if "vs." in matchup:
                    return matchup.split("vs.")[1].strip()
                elif "@" in matchup:
                    return matchup.split("@")[1].strip()
                return ""
            df["OPP_ABBR"] = df["MATCHUP"].apply(extract_opp)

        df = df.sort_values(["PLAYER_ID", "GAME_DATE_DT"]).reset_index(drop=True)

        # Merge pace from team metrics
        if "PACE" not in df.columns and not df_teams.empty:
            team_pace = df_teams[["TEAM_NAME", "PACE"]].copy()
            df = df.merge(team_pace, on="TEAM_NAME", how="left")
            df["PACE"] = df["PACE"].fillna(league_pace if (league_pace := df_teams["PACE"].mean()) else 100)

        # Pre-compute opponent defense ranks for all teams
        opp_rank_map = self._precompute_opp_ranks(df_teams)
        league_pace = df_teams["PACE"].mean() if not df_teams.empty else 100

        for stat in self.stats:
            try:
                coef = self._calibrate_stat_vectorized(df, opp_rank_map, stat, min_games, league_pace)
                self.coefficients[stat] = coef
                logger.info(f"  {stat}: R²={coef.r2:.3f}, n={coef.n_samples}")
            except Exception as e:
                logger.warning(f"Failed to calibrate {stat}: {e}")
                # Default fallback
                self.coefficients[stat] = FactorCoefficients(stat=stat)

        return self.coefficients

    def _precompute_opp_ranks(self, df_teams: pd.DataFrame) -> dict:
        """Pre-compute opponent defensive ranks indexed by both TEAM_NAME and abbreviation."""
        opp_col_map = {
            "PTS": "OPP_PTS", "REB": "OPP_REB", "AST": "OPP_AST",
            "FG3M": "OPP_FG3M", "PRA": "OPP_PRA", "PR": "OPP_PR",
            "PA": "OPP_PA", "RA": "OPP_RA"
        }
        # Map full team name -> abbreviation so OPP_ABBR lookups match reliably
        full_to_abbr = {}
        try:
            from nba_api.stats.static import teams as nba_static_teams
            for t in nba_static_teams.get_teams():
                full_to_abbr[t["full_name"].lower()] = t["abbreviation"].upper()
        except Exception:
            pass

        ranks = {}
        for stat, opp_stat in opp_col_map.items():
            if opp_stat in df_teams.columns:
                df_sorted = df_teams.sort_values(opp_stat, ascending=True).reset_index(drop=True)
                stat_ranks = {}
                for i, row in df_sorted.iterrows():
                    rank_val = float(i + 1)
                    team_name = str(row["TEAM_NAME"])
                    stat_ranks[team_name] = rank_val
                    abbr = full_to_abbr.get(team_name.lower())
                    if abbr:
                        stat_ranks[abbr] = rank_val
                ranks[stat] = stat_ranks
            else:
                ranks[stat] = {}
        return ranks

    def _calibrate_stat_vectorized(
        self,
        df: pd.DataFrame,
        opp_rank_map: dict,
        stat: str,
        min_games: int,
        league_pace: float
    ) -> FactorCoefficients:
        """Calibrate factors for a single stat using vectorized operations."""

        # Compute rolling baselines for all players at once using expanding windows
        # We'll use expanding().apply() with a custom function for weighted average

        # First, get only players with enough games
        player_counts = df.groupby("PLAYER_ID").size()
        valid_players = player_counts[player_counts >= min_games].index
        df_valid = df[df["PLAYER_ID"].isin(valid_players)].copy()

        if len(df_valid) < 50:
            raise ValueError(f"Insufficient data for {stat}: {len(df_valid)} samples")

        # Compute rolling stats per player using expanding
        # We need L5, L10, L20, Season averages for each game using PRIOR games only

        # Use shift to exclude current game from rolling window
        df_valid[f"{stat}_shifted"] = df_valid.groupby("PLAYER_ID")[stat].shift(1)

        # Expanding windows on shifted data (prior games only)
        grouped = df_valid.groupby("PLAYER_ID")[f"{stat}_shifted"]

        # Rolling means with min_periods
        l5 = grouped.rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
        l10 = grouped.rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
        l20 = grouped.rolling(window=20, min_periods=1).mean().reset_index(level=0, drop=True)
        season = grouped.expanding(min_periods=1).mean().reset_index(level=0, drop=True)

        df_valid["l5"] = l5
        df_valid["l10"] = l10
        df_valid["l20"] = l20
        df_valid["season"] = season

        # Baseline: weighted recent average
        df_valid["baseline"] = 0.4 * df_valid["l5"] + 0.35 * df_valid["l10"] + 0.25 * df_valid["l20"]

        # Drop rows where baseline is NaN (first game of each player)
        df_valid = df_valid.dropna(subset=["baseline"])

        if len(df_valid) < 50:
            raise ValueError(f"Insufficient valid data for {stat}: {len(df_valid)} samples")

        # Residual
        df_valid["residual"] = df_valid[stat] - df_valid["baseline"]

        # Features (vectorized) - is_home already created in calibrate()
        if "is_home" not in df_valid.columns:
            df_valid["is_home"] = 0

        # Opponent defense rank
        opp_col_map = {
            "PTS": "OPP_PTS", "REB": "OPP_REB", "AST": "OPP_AST",
            "FG3M": "OPP_FG3M", "PRA": "OPP_PRA", "PR": "OPP_PR",
            "PA": "OPP_PA", "RA": "OPP_RA"
        }
        opp_stat = opp_col_map.get(stat, "OPP_PTS")
        df_valid["opp_def_rank"] = df_valid["OPP_ABBR"].map(
            lambda x: opp_rank_map.get(stat, {}).get(x, 15.0)
        ).fillna(15.0)

        # Pace
        df_valid["pace"] = df_valid.get("PACE", 100).fillna(100)
        df_valid["pace_diff"] = df_valid["pace"] - league_pace

        # Rest days (vectorized)
        df_valid["prev_game_date"] = df_valid.groupby("PLAYER_ID")["GAME_DATE_DT"].shift(1)
        df_valid["rest_days"] = (df_valid["GAME_DATE_DT"] - df_valid["prev_game_date"]).dt.days - 1
        df_valid["rest_days"] = df_valid["rest_days"].fillna(3).clip(0, 3)
        df_valid["is_b2b"] = (df_valid["rest_days"] == 0).astype(int)

        # Usage trend (minutes) - NBA API uses MIN not MIN_NUM
        if "MIN" in df_valid.columns:
            min_shifted = df_valid.groupby("PLAYER_ID")["MIN"].shift(1)
            min_l5 = min_shifted.groupby(df_valid["PLAYER_ID"]).rolling(window=5, min_periods=1).mean().reset_index(level=0, drop=True)
            min_l10 = min_shifted.groupby(df_valid["PLAYER_ID"]).rolling(window=10, min_periods=1).mean().reset_index(level=0, drop=True)
            df_valid["min_l5"] = min_l5
            df_valid["min_l10"] = min_l10
            df_valid["usage_trend"] = (df_valid["min_l5"] - df_valid["min_l10"]) / (df_valid["min_l10"] + 1e-8)
            df_valid["usage_trend"] = df_valid["usage_trend"].fillna(0)
        else:
            df_valid["usage_trend"] = 0

        # Build feature matrix
        feature_cols = ["is_home", "opp_def_rank", "pace_diff", "rest_days", "is_b2b", "usage_trend"]
        X = df_valid[feature_cols].fillna(0).values
        y = df_valid["residual"].values

        # Ridge regression
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0], cv=5)
        model.fit(X_scaled, y)

        # Map coefficients back to original scale
        coef_scaled = model.coef_
        coef_orig = coef_scaled / scaler.scale_
        intercept = model.intercept_ - np.sum(coef_orig * scaler.mean_)

        preds = model.predict(X_scaled)
        r2 = 1 - np.sum((y - preds)**2) / np.sum((y - y.mean())**2)

        return FactorCoefficients(
            stat=stat,
            home_advantage=float(coef_orig[0]),
            opp_def_rank_coef=float(coef_orig[1]),
            pace_coef=float(coef_orig[2]),
            rest_days_coef=float(coef_orig[3]),
            b2b_penalty=float(coef_orig[4]),
            usage_boost_coef=float(coef_orig[5]),
            intercept=float(intercept),
            r2=float(r2),
            n_samples=len(y)
        )

    def _get_opp_def_rank(self, df_teams: pd.DataFrame, opponent: str, stat: str) -> float:
        """Get opponent defensive rank for stat (supports TEAM_NAME or abbreviation)."""
        if df_teams.empty or not opponent:
            return 15.0

        opp_ranks = self._precompute_opp_ranks(df_teams).get(stat, {})
        opp_upper = opponent.strip().upper()
        if opp_upper in opp_ranks:
            return float(opp_ranks[opp_upper])
        if opponent in opp_ranks:
            return float(opp_ranks[opponent])
        opp_lower = opponent.strip().lower()
        for team_key, rank in opp_ranks.items():
            if opp_lower in team_key.lower():
                return float(rank)

        return 15.0

    def apply_factors(
        self,
        baseline: float,
        stat: str,
        is_home: bool,
        opponent: str,
        df_teams: pd.DataFrame,
        pace: float,
        rest_days: int,
        usage_boost: float = 1.0
    ) -> float:
        """Apply calibrated factors to baseline projection."""
        if stat not in self.coefficients:
            return baseline

        c = self.coefficients[stat]
        opp_rank = self._get_opp_def_rank(df_teams, opponent, stat)
        league_pace = df_teams["PACE"].mean() if not df_teams.empty else 100
        pace_diff = pace - league_pace

        # Additive adjustments
        adj = c.intercept
        adj += c.home_advantage * (1 if is_home else 0)
        adj += c.opp_def_rank_coef * (opp_rank - 15)  # Centered at league average
        adj += c.pace_coef * pace_diff
        adj += c.rest_days_coef * min(rest_days, 3)
        adj += c.b2b_penalty * (1 if rest_days == 0 else 0)
        adj += c.usage_boost_coef * (usage_boost - 1.0)

        return baseline + adj

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {stat: coef.to_dict() for stat, coef in self.coefficients.items()}
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> "FactorCalibrator":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(stats=list(data.keys()))
        obj.coefficients = {stat: FactorCoefficients.from_dict(d) for stat, d in data.items()}
        return obj


def estimate_factors(
    df_gamelogs: pd.DataFrame,
    df_teams: pd.DataFrame,
    stats: list[str] = None
) -> dict[str, FactorCoefficients]:
    """Convenience function to estimate all factors."""
    calibrator = FactorCalibrator(stats)
    return calibrator.calibrate(df_gamelogs, df_teams)
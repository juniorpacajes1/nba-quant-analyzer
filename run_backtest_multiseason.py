#!/usr/bin/env python
"""
Multi-Season Backtest for NBA Quant Analyzer - FULL INTEGRATED VERSION.

Trains on multiple historical seasons, validates on target season using walk-forward.
Integrates:
- FactorCalibrator: Empirically calibrated contextual factors (home, opponent, pace, rest, usage)
- DistributionSelector: Automatic distribution selection (Normal, NegBin, Poisson, Gamma, LogNormal)
- CopulaModel: Gaussian copula for joint (PTS, REB, AST) distribution -> coherent PRA/PR/PA/RA
- ProbabilityCalibrator: Isotonic/Platt calibration for predicted probabilities

Usage:
    python run_backtest_multiseason.py \
        --train-seasons 2022-23 2023-24 \
        --val-season 2024-25 \
        --step-days 30 \
        --stats PTS REB AST FG3M PRA PR PA RA
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import math
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from data.nba_client import NBAClient, APIConfig
from backtesting.walkforward import WalkForwardValidator, WalkForwardConfig
from backtesting.calibration import CalibrationAnalyzer
from backtesting.metrics import MetricsCalculator
from backtesting.report import BacktestReport
from models.projection_fast import FastProjectionModel as ProjectionModel
from models.factors import FactorCalibrator
from models.distribution import DistributionSelector
from models.correlation import estimate_correlation_matrix, combo_prob_over
from models.calibrator import ProbabilityCalibrator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================
# DATA LOADING
# ============================================================

def load_multi_season_data(train_seasons: list[str], val_season: str, cache_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load gamelogs from training seasons and team metrics from val season.

    Returns:
        df_teams: Team metrics for VAL season (current defensive context)
        df_train_gamelogs: Concatenated gamelogs from TRAIN seasons only (for initial training)
        df_val_gamelogs: Gamelogs from VAL season (for walk-forward)
    """
    nba = NBAClient(APIConfig(cache_dir=cache_dir))

    # Team metrics from VAL season (current opponent strength)
    logger.info(f"Loading team metrics for {val_season}...")
    df_teams = nba.get_team_metrics(val_season)

    # Gamelogs from all TRAINING seasons only (no val_season to prevent leakage)
    all_gamelogs = []
    for season in train_seasons:
        logger.info(f"Loading gamelogs for {season}...")
        df = nba.get_all_gamelogs_enriched(season)
        df["SEASON"] = season
        all_gamelogs.append(df)
        logger.info(f"  {season}: {len(df)} gamelogs")

    df_train_gamelogs = pd.concat(all_gamelogs, ignore_index=True)
    df_train_gamelogs = df_train_gamelogs.sort_values("GAME_DATE_DT").reset_index(drop=True)

    # Also load val_season gamelogs for walk-forward validation
    logger.info(f"Loading gamelogs for {val_season} (validation)...")
    df_val_gamelogs = nba.get_all_gamelogs_enriched(val_season)
    df_val_gamelogs["SEASON"] = val_season
    df_val_gamelogs = df_val_gamelogs.sort_values("GAME_DATE_DT").reset_index(drop=True)

    logger.info(f"Training gamelogs: {len(df_train_gamelogs)} across {len(train_seasons)} seasons")
    logger.info(f"Validation gamelogs: {len(df_val_gamelogs)}")
    return df_teams, df_train_gamelogs, df_val_gamelogs


# Realistic sportsbook minimum prop lines for rotation players
DEFAULT_MIN_LINES: dict[str, float] = {
    "PTS": 7.5,
    "REB": 3.5,
    "AST": 2.5,
    "FG3M": 1.5,
    "PRA": 15.5,
    "PR": 11.5,
    "PA": 10.5,
    "RA": 6.5,
}


def compute_causal_balanced_median_line(
    series: pd.Series,
    window: int = 30,
    min_periods: int = 5,
) -> pd.Series:
    """
    Build a strictly causal half-point prop line around each player's rolling median.

    For each game i, looks ONLY at prior games [max(0, i-window) : i], computes the
    rolling median `med`, and picks between the two surrounding half-point lines
    (floor(med) - 0.5 vs floor(med) + 0.5) whichever yields an empirical prior
    hit rate closest to 50% (mimicking a balanced -110/-110 sportsbook line).
    """
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    for i in range(min_periods, n):
        w = vals[max(0, i - window):i]
        w = w[~np.isnan(w)]
        if len(w) < min_periods:
            continue
        med = float(np.median(w))
        c_low = max(0.5, math.floor(med) - 0.5)
        c_high = math.floor(med) + 0.5
        p_low = float(np.mean(w > c_low))
        p_high = float(np.mean(w > c_high))
        out[i] = c_low if abs(p_low - 0.5) <= abs(p_high - 0.5) else c_high
    return pd.Series(out, index=series.index)


def prepare_lines_data(
    df_all_gamelogs: pd.DataFrame,
    val_season: str,
    stats: list[str],
    min_prior_games: int = 10,
    min_avg_minutes: float = 20.0,
    min_lines: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    Prepare realistic, strictly causal proxy lines for validation season:
    - Uses balanced rolling-median half-point lines (~50% base OVER rate, zero leakage).
    - Filters to relevant rotation players (causal L10 avg minutes >= min_avg_minutes)
      and realistic minimum sportsbook lines (e.g. PTS >= 7.5, REB >= 3.5, AST >= 2.5).
    """
    min_line_map = DEFAULT_MIN_LINES if min_lines is None else min_lines

    df_sorted = df_all_gamelogs.sort_values(["PLAYER_ID", "GAME_DATE_DT"]).reset_index(drop=True)
    prior_count = df_sorted.groupby("PLAYER_ID").cumcount()

    # Strictly causal L10 average minutes (prior games only)
    min_col = "MIN_NUM" if "MIN_NUM" in df_sorted.columns else "MIN"
    if min_col in df_sorted.columns and min_avg_minutes > 0:
        min_l10 = df_sorted.groupby("PLAYER_ID")[min_col].transform(
            lambda x: x.shift(1).rolling(10, min_periods=5).mean()
        )
        rotation_mask = min_l10 >= min_avg_minutes
    else:
        rotation_mask = pd.Series(True, index=df_sorted.index)

    is_val = (df_sorted["SEASON"] == val_season) & (prior_count >= min_prior_games) & rotation_mask

    lines_data = []
    for stat in stats:
        if stat not in df_sorted.columns:
            continue

        half_point_line = df_sorted.groupby("PLAYER_ID", group_keys=False)[stat].apply(
            compute_causal_balanced_median_line, window=30, min_periods=5
        )
        min_l = min_line_map.get(stat, 0.5)

        mask = is_val & df_sorted[stat].notna() & half_point_line.notna() & (half_point_line >= min_l)
        stat_df = pd.DataFrame({
            "game_date": df_sorted.loc[mask, "GAME_DATE_DT"].values,
            "player_id": df_sorted.loc[mask, "PLAYER_ID"].values,
            "player_name": df_sorted.loc[mask, "PLAYER_NAME"].values,
            "stat": stat,
            "line": half_point_line.loc[mask].astype(float).values,
            "is_home": (df_sorted.loc[mask, "LOC"] == "Local").values,
            "opponent": df_sorted.loc[mask, "OPP_ABBR"].values,
        })
        base_over = (df_sorted.loc[mask, stat].values > stat_df["line"].values).mean() if len(stat_df) else 0.0
        logger.info(f"  {stat:4s} lines (min>={min_avg_minutes:.0f}m, line>={min_l}): {len(stat_df)} | Base Hit OVER={base_over*100:.1f}%")
        lines_data.append(stat_df)

    lines_df = pd.concat(lines_data, ignore_index=True)
    logger.info(f"  Total rotation validation lines ({val_season}): {len(lines_df)}")
    return lines_df


# ============================================================
# ADVANCED MODEL INTEGRATION (OPTIMIZED)
# ============================================================

class EnhancedPredictor:
    """
    Enhanced predictor integrating:
    - Base projection model (FastProjectionModel)
    - FactorCalibrator for contextual adjustments
    - DistributionSelector for proper probability distributions
    - CopulaModel for combo stats (PRA/PR/PA/RA) - analytical only
    - ProbabilityCalibrator for calibrated probabilities

    OPTIMIZED: Uses batch prediction, caches distribution fits, avoids Monte Carlo.
    """

    def __init__(
        self,
        base_models: dict[str, ProjectionModel],
        factor_calibrator: FactorCalibrator,
        dist_selector: DistributionSelector,
        copula_models: dict[int, object],  # player_id -> CopulaModel
        prob_calibrator: ProbabilityCalibrator,
        stats: list[str],
        df_teams: pd.DataFrame
    ):
        self.base_models = base_models
        self.factor_calibrator = factor_calibrator
        self.dist_selector = dist_selector
        self.copula_models = copula_models
        self.prob_calibrator = prob_calibrator
        self.stats = stats
        self.df_teams = df_teams

        # Cache for distribution fits (player_id, stat) -> fit
        self._dist_cache: dict[tuple, object] = {}
        # Pre-compute league pace
        self._league_pace = df_teams["PACE"].mean() if not df_teams.empty else 100
        # Pre-compute opponent defense ranks
        self._opp_rank_cache = self._build_opp_rank_cache()

    def _build_opp_rank_cache(self) -> dict:
        """Pre-compute opponent defensive ranks indexed by TEAM_NAME and abbreviation."""
        opp_col_map = {
            "PTS": "OPP_PTS", "REB": "OPP_REB", "AST": "OPP_AST",
            "FG3M": "OPP_FG3M", "PRA": "OPP_PRA", "PR": "OPP_PR",
            "PA": "OPP_PA", "RA": "OPP_RA"
        }
        full_to_abbr = {}
        try:
            from nba_api.stats.static import teams as nba_static_teams
            for t in nba_static_teams.get_teams():
                full_to_abbr[t["full_name"].lower()] = t["abbreviation"].upper()
        except Exception:
            pass

        ranks = {}
        for stat, opp_stat in opp_col_map.items():
            if opp_stat in self.df_teams.columns:
                df_sorted = self.df_teams.sort_values(opp_stat, ascending=True).reset_index(drop=True)
                stat_ranks = {}
                for i, row in df_sorted.iterrows():
                    rank_val = float(i + 1)
                    tname = str(row["TEAM_NAME"])
                    stat_ranks[tname] = rank_val
                    abbr = full_to_abbr.get(tname.lower())
                    if abbr:
                        stat_ranks[abbr] = rank_val
                ranks[stat] = stat_ranks
            else:
                ranks[stat] = {}
        return ranks

    def _get_opp_rank(self, stat: str, opponent_abbr: str) -> float:
        """Fast opponent rank lookup by abbreviation or team name."""
        if not opponent_abbr:
            return 15.0
        stat_ranks = self._opp_rank_cache.get(stat, {})
        opp_upper = str(opponent_abbr).strip().upper()
        if opp_upper in stat_ranks:
            return float(stat_ranks[opp_upper])
        for team_name, rank in stat_ranks.items():
            if opp_upper.lower() in team_name.lower():
                return float(rank)
        return 15.0

    def _compute_centered_prob_over(
        self,
        stat: str,
        proj: float,
        line: float,
        recent_vals: np.ndarray,
    ) -> float:
        """
        Compute P(Y > line) centered at `proj` using player's recent dispersion
        regularized with model RMSE.
        Uses discrete NegBin/Poisson for count stats (REB, AST, FG3M) and
        Normal distribution for continuous/high-count stats (PTS, combos).
        """
        train_rmse = 5.0
        if stat in self.base_models:
            train_rmse = max(float(self.base_models[stat].train_metrics_.get("train_rmse", 5.0)), 0.5)

        if len(recent_vals) >= 10:
            player_var = float(np.var(recent_vals, ddof=1))
            # Shrink player variance toward model RMSE^2 for stability
            blend_var = 0.6 * player_var + 0.4 * (train_rmse ** 2)
        else:
            blend_var = train_rmse ** 2

        if stat in ("REB", "AST", "FG3M"):
            mu = max(float(proj), 0.1)
            k_thresh = math.floor(line)
            if blend_var > mu + 1e-4:
                r = (mu ** 2) / (blend_var - mu)
                p = r / (r + mu)
                prob_over = float(1.0 - scipy_stats.nbinom.cdf(k_thresh, r, p))
            else:
                prob_over = float(1.0 - scipy_stats.poisson.cdf(k_thresh, mu))
        else:
            sigma = max(math.sqrt(blend_var), 0.5)
            prob_over = 1.0 - 0.5 * (1.0 + math.erf((line - proj) / (sigma * math.sqrt(2.0))))

        return float(np.clip(prob_over, 0.01, 0.99))

    def predict_batch(self, lines_df: pd.DataFrame, train_df: pd.DataFrame, target_date: pd.Timestamp) -> list[tuple]:
        """
        Batch prediction for all lines on a given date.
        Uses vectorized feature prediction per stat, avoids double-counting
        contextual factors already learned by FastProjectionModel, and centers
        probabilities on the model projection.

        Returns list of (projection, prob_over, prob_under) for each line.
        """
        n_rows = len(lines_df)
        if n_rows == 0:
            return []

        # Group causal player history (already chronologically sorted in walkforward,
        # sort per player only if needed)
        player_ids_needed = set(lines_df["player_id"].unique())
        sub_hist = train_df[train_df["PLAYER_ID"].isin(player_ids_needed)]
        if not sub_hist["GAME_DATE_DT"].is_monotonic_increasing:
            sub_hist = sub_hist.sort_values(["PLAYER_ID", "GAME_DATE_DT"])
        player_hists = {pid: grp for pid, grp in sub_hist.groupby("PLAYER_ID", sort=False)}

        # Step 1: Vectorized base projections per stat
        base_projs = np.empty(n_rows, dtype=float)
        has_enough_hist = np.zeros(n_rows, dtype=bool)
        rows_list = list(lines_df.itertuples(index=False))

        stat_indices: dict[str, list[int]] = {}
        stat_feats: dict[str, list[dict]] = {}

        for i, row in enumerate(rows_list):
            stat = row.stat
            line = float(row.line)
            player_id = row.player_id
            is_home = bool(getattr(row, "is_home", True))

            player_hist = player_hists.get(player_id)
            if player_hist is None or len(player_hist) < 10:
                # Fallback to available historical mean or line
                if player_hist is not None and len(player_hist) > 0 and stat in player_hist.columns:
                    base_projs[i] = float(player_hist[stat].mean())
                else:
                    base_projs[i] = line
                continue

            has_enough_hist[i] = True
            if stat in self.base_models:
                feats = self.base_models[stat].extract_latest_features(
                    player_hist, target_date, is_home
                )
                stat_indices.setdefault(stat, []).append(i)
                stat_feats.setdefault(stat, []).append(feats)
            else:
                base_projs[i] = float(player_hist[stat].tail(20).mean()) if stat in player_hist.columns else line

        for stat, idxs in stat_indices.items():
            preds = self.base_models[stat].predict_from_features(stat_feats[stat])
            for idx, val in zip(idxs, preds):
                base_projs[idx] = float(val)

        # Step 2: Apply non-overlapping opponent defense adjustment + centered probability
        results = []
        for i, row in enumerate(rows_list):
            stat = row.stat
            line = float(row.line)
            opponent = getattr(row, "opponent", "")
            player_id = row.player_id

            if not has_enough_hist[i]:
                results.append((float(base_projs[i]), 0.5, 0.5))
                continue

            player_hist = player_hists[player_id]
            adjusted_proj = float(base_projs[i])

            # Apply only opponent defensive rank adjustment (FastProjectionModel already
            # models home/away, rest_days, b2b, minutes_trend, usage_rate, avoiding double-counting)
            if self.factor_calibrator is not None and stat in self.factor_calibrator.coefficients:
                c = self.factor_calibrator.coefficients[stat]
                if abs(c.opp_def_rank_coef) > 1e-8:
                    opp_rank = self._get_opp_rank(stat, opponent)
                    adjusted_proj += c.opp_def_rank_coef * (opp_rank - 15.0)

            adjusted_proj = max(0.0, adjusted_proj)

            # Compute probability centered on adjusted_proj
            recent_vals = (
                player_hist[stat].tail(50).dropna().values
                if stat in player_hist.columns
                else np.array([], dtype=float)
            )
            prob_over = self._compute_centered_prob_over(stat, adjusted_proj, line, recent_vals)

            # Combo stats via Copula if available
            if stat in ["PRA", "PR", "PA", "RA"] and player_id in self.copula_models:
                copula = self.copula_models[player_id]
                if hasattr(copula, 'prob_pra_over_analytical') and stat == "PRA":
                    prob_over = copula.prob_pra_over_analytical(line)
                elif hasattr(copula, 'prob_pr_over_analytical') and stat == "PR":
                    prob_over = copula.prob_pr_over_analytical(line)
                elif hasattr(copula, 'prob_pa_over_analytical') and stat == "PA":
                    prob_over = copula.prob_pa_over_analytical(line)
                elif hasattr(copula, 'prob_ra_over_analytical') and stat == "RA":
                    prob_over = copula.prob_ra_over_analytical(line)
                prob_over = float(np.clip(prob_over, 0.01, 0.99))

            # Apply probability calibration if fitted
            if self.prob_calibrator is not None and len(self.prob_calibrator.calibrators) > 0:
                try:
                    prob_over_cal = self.prob_calibrator.predict(
                        np.array([prob_over]),
                        stat=stat,
                        model="default",
                        side="OVER"
                    )
                    if prob_over_cal is not None and len(prob_over_cal) > 0:
                        prob_over = float(np.clip(prob_over_cal[0], 0.01, 0.99))
                except Exception as e:
                    logger.debug(f"Probability calibration failed: {e}")

            prob_under = 1.0 - prob_over
            results.append((adjusted_proj, prob_over, prob_under))

        return results

    # Keep single predict for compatibility
    def predict(self, player_hist: pd.DataFrame, line_row: pd.Series, df_teams: pd.DataFrame) -> tuple[float, float, float]:
        """Single prediction for compatibility - uses batch internally."""
        lines_df = pd.DataFrame([line_row])
        results = self.predict_batch(lines_df, player_hist, line_row["game_date"])
        return results[0]


def build_copula_models(df_gamelogs: pd.DataFrame, min_games: int = 20) -> dict[int, object]:
    """Build copula models for all players with enough data."""
    logger.info("Building copula models for combo stats...")
    copula_models = {}

    player_counts = df_gamelogs["PLAYER_ID"].value_counts()
    valid_players = player_counts[player_counts >= min_games].index

    for pid in valid_players:
        try:
            copula = estimate_correlation_matrix(df_gamelogs, pid, min_games=min_games)
            if copula:
                copula_models[pid] = copula
        except Exception as e:
            logger.debug(f"Failed copula for player {pid}: {e}")

    logger.info(f"Built {len(copula_models)} copula models")
    return copula_models


def calibrate_factors(df_gamelogs: pd.DataFrame, df_teams: pd.DataFrame, stats: list[str]) -> FactorCalibrator:
    """Calibrate contextual factors on historical data."""
    logger.info("Calibrating contextual factors...")
    factor_cal = FactorCalibrator(stats=stats)
    factor_cal.calibrate(df_gamelogs, df_teams, min_games=20)
    return factor_cal


def build_model_fn(
    stats: list[str],
    factor_calibrator: FactorCalibrator,
    dist_selector: DistributionSelector,
    copula_models: dict,
    df_teams: pd.DataFrame,
    prob_calibrator_: ProbabilityCalibrator = None
):
    """
    Create model factory function for walk-forward validator.

    This function is called at each walk-forward step with the training data
    available up to that point. It trains fresh models on that data.
    """
    # Capture the prob_calibrator in a closure to avoid UnboundLocalError
    prob_calibrator = prob_calibrator_

    def model_fn(train_df: pd.DataFrame, train_teams: pd.DataFrame, **kwargs) -> EnhancedPredictor:
        """Train models on the given training data."""
        # Train base projection models
        base_models = {}
        for stat in stats:
            if stat in ["PRA", "PR", "PA", "RA"]:
                continue
            try:
                model = ProjectionModel(stat=stat, model_type="ridge", min_games=10)
                model.fit(train_df, train_teams)
                base_models[stat] = model
            except Exception as e:
                logger.warning(f"  Failed to train {stat}: {e}")

        # Use pre-fitted probability calibrator (or create new one if not provided)
        if prob_calibrator is None:
            prob_calibrator_local = ProbabilityCalibrator(method="platt")
        else:
            prob_calibrator_local = prob_calibrator

        return EnhancedPredictor(
            base_models=base_models,
            factor_calibrator=factor_calibrator,
            dist_selector=dist_selector,
            copula_models=copula_models,
            prob_calibrator=prob_calibrator_local,
            stats=stats,
            df_teams=df_teams
        )

    return model_fn


def fit_probability_calibrator_on_training(
    df_train: pd.DataFrame,
    df_teams: pd.DataFrame,
    stats: list[str],
    factor_calibrator: FactorCalibrator,
    dist_selector: DistributionSelector,
    copula_models: dict,
    min_games: int = 10,
    method: str = "platt",
    cv_splits: int = 5
) -> ProbabilityCalibrator:
    """
    Pre-fit probability calibrator on training data using out-of-fold predictions.

    This simulates what the model would predict on training data and calibrates
    those probabilities, so they can be applied during walk-forward validation.
    """
    logger.info("Pre-fitting probability calibrator on training data...")

    # We'll do a simplified version: generate predictions on a sample of training data
    # using a model trained on earlier data (temporal split)

    # Sort by date
    df_train = df_train.sort_values("GAME_DATE_DT").reset_index(drop=True)

    # Use first 70% for training, last 30% for calibration
    split_idx = int(len(df_train) * 0.7)
    df_cal_train = df_train.iloc[:split_idx]
    df_cal_val = df_train.iloc[split_idx:]

    # Train base models on calibration training set
    base_models = {}
    for stat in stats:
        if stat in ["PRA", "PR", "PA", "RA"]:
            continue
        try:
            model = ProjectionModel(stat=stat, model_type="ridge", min_games=min_games)
            model.fit(df_cal_train, df_teams)
            base_models[stat] = model
        except Exception as e:
            logger.warning(f"  Failed to train {stat} for calibration: {e}")

    # Create predictor for calibration
    cal_predictor = EnhancedPredictor(
        base_models=base_models,
        factor_calibrator=factor_calibrator,
        dist_selector=dist_selector,
        copula_models=copula_models,
        prob_calibrator=None,  # No calibration yet
        stats=stats,
        df_teams=df_teams
    )

    # Generate calibration predictions using the SAME causal balanced-median proxy lines
    # and rotation filters as validation (no leakage, matched distribution)
    df_train_by_player = df_train.sort_values(["PLAYER_ID", "GAME_DATE_DT"]).reset_index(drop=True)
    min_col = "MIN_NUM" if "MIN_NUM" in df_train_by_player.columns else "MIN"
    if min_col in df_train_by_player.columns:
        df_train_by_player["_min_l10"] = df_train_by_player.groupby("PLAYER_ID")[min_col].transform(
            lambda x: x.shift(1).rolling(10, min_periods=5).mean()
        )
    else:
        df_train_by_player["_min_l10"] = 30.0

    cal_data = []
    for stat in stats:
        if stat in ["PRA", "PR", "PA", "RA"]:
            continue
        if stat not in df_cal_val.columns:
            continue

        df_train_by_player["_proxy_line"] = df_train_by_player.groupby("PLAYER_ID", group_keys=False)[stat].apply(
            compute_causal_balanced_median_line, window=30, min_periods=5
        )
        min_l = DEFAULT_MIN_LINES.get(stat, 0.5)

        val_start_date = df_cal_val["GAME_DATE_DT"].min()
        stat_games = df_train_by_player[
            (df_train_by_player["GAME_DATE_DT"] >= val_start_date)
            & df_train_by_player[stat].notna()
            & df_train_by_player["_proxy_line"].notna()
            & (df_train_by_player["_min_l10"] >= 20.0)
            & (df_train_by_player["_proxy_line"] >= min_l)
        ].copy()
        if len(stat_games) > 1000:
            stat_games = stat_games.sample(n=1000, random_state=42)

        for _, row in stat_games.iterrows():
            player_id = row["PLAYER_ID"]
            game_date = row["GAME_DATE_DT"]
            actual = float(row[stat])
            proxy_line = float(row["_proxy_line"])
            is_home = row.get("LOC", "") == "Local"
            opponent = row.get("OPP_ABBR", "")

            # Strictly prior history up to game_date
            player_hist = df_train_by_player[
                (df_train_by_player["PLAYER_ID"] == player_id)
                & (df_train_by_player["GAME_DATE_DT"] < game_date)
            ]
            if len(player_hist) < min_games:
                continue

            line_row_for_pred = pd.Series({
                "stat": stat,
                "line": proxy_line,
                "game_date": game_date,
                "is_home": is_home,
                "opponent": opponent,
                "player_id": player_id
            })

            try:
                _, prob_over, _ = cal_predictor.predict(player_hist, line_row_for_pred, df_teams)
                # Calibrate P(actual > proxy_line) directly against I(actual > proxy_line)
                hit = 1 if actual > proxy_line else 0
                cal_data.append({
                    "prob_over": prob_over,
                    "hit": hit,
                    "stat": stat,
                    "game_date": game_date,
                })
            except Exception as e:
                logger.debug(f"Calibration prediction failed: {e}")

    if len(cal_data) < 50:
        logger.warning(f"Insufficient calibration data ({len(cal_data)} samples), returning unfitted calibrator")
        return ProbabilityCalibrator(method=method)

    cal_df = pd.DataFrame(cal_data).sort_values("game_date").reset_index(drop=True)
    logger.info(f"Calibration data: {len(cal_df)} samples across {cal_df['stat'].nunique()} stats")

    # Fit calibrator
    prob_cal = ProbabilityCalibrator(method=method, cv_splits=cv_splits)

    # Add required columns for fit_cv
    cal_df["side"] = "OVER"
    cal_df["model"] = "default"
    cal_df["hit_over"] = cal_df["hit"]  # fit_cv expects hit_over column

    try:
        cv_results = prob_cal.fit_cv(cal_df)
        logger.info(f"Probability calibrator fitted with {len(cv_results)} folds")
    except Exception as e:
        logger.warning(f"Probability calibration CV failed: {e}")
        # Fallback: fit on all data per stat
        for stat in cal_df["stat"].unique():
            stat_data = cal_df[cal_df["stat"] == stat]
            if len(stat_data) >= 20:
                try:
                    prob_cal.fit(
                        stat_data["prob_over"].values,
                        stat_data["hit"].values,
                        stat=stat,
                        model="default",
                        side="OVER"
                    )
                    logger.info(f"Probability calibrator fitted for {stat} on full calibration set")
                except Exception as e2:
                    logger.warning(f"Probability calibration fallback failed for {stat}: {e2}")

    return prob_cal


# ============================================================
# MAIN BACKTEST PIPELINE
# ============================================================

def run_backtest(
    train_seasons: list[str],
    val_season: str,
    stats: list[str],
    output_dir: Path,
    min_train: int = 500,
    step_days: int = 30,
    cache_dir: Path = Path("data/cache/nba"),
    min_avg_minutes: float = 20.0,
):
    """Run complete multi-season backtest pipeline with full integration."""
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info(f"MULTI-SEASON BACKTEST (FULL INTEGRATION)")
    logger.info(f"  Train: {', '.join(train_seasons)}")
    logger.info(f"  Validate: {val_season}")
    logger.info(f"  Stats: {stats}")
    logger.info(f"  Step: {step_days} days, Min train: {min_train}, Min L10 min: {min_avg_minutes}")
    logger.info("=" * 60)

    # 1. Load data
    df_teams, df_train_gamelogs, df_val_gamelogs = load_multi_season_data(train_seasons, val_season, cache_dir)

    # 2. Combine train + val gamelogs for causal line construction and walk-forward
    df_all_gamelogs = pd.concat([df_train_gamelogs, df_val_gamelogs], ignore_index=True)
    df_all_gamelogs = df_all_gamelogs.sort_values("GAME_DATE_DT").reset_index(drop=True)

    # 3. Prepare causal balanced-median validation lines filtered to rotation players
    lines_df = prepare_lines_data(
        df_all_gamelogs,
        val_season,
        stats,
        min_prior_games=10,
        min_avg_minutes=min_avg_minutes,
    )

    # 4. Calibrate contextual factors on TRAINING data only (no leakage)
    logger.info("Calibrating factors on training data...")
    factor_calibrator = calibrate_factors(df_train_gamelogs, df_teams, stats)

    # 5. Initialize distribution selector
    dist_selector = DistributionSelector(min_samples=15, criterion="aic")

    # 6. Build copula models for combo stats (on training data)
    copula_models = build_copula_models(df_train_gamelogs, min_games=20)

    # 7. Pre-fit probability calibrator on training data
    prob_calibrator = fit_probability_calibrator_on_training(
        df_train_gamelogs, df_teams, stats, factor_calibrator, dist_selector, copula_models
    )

    # 8. Walk-forward validation on val_season
    logger.info("Running walk-forward validation...")
    config = WalkForwardConfig(
        season=val_season,
        stats=stats,
        min_games_train=min_train,
        step_days=step_days,
        cache_dir=output_dir / "wf_cache"
    )

    model_fn = build_model_fn(stats, factor_calibrator, dist_selector, copula_models, df_teams, prob_calibrator)

    validator = WalkForwardValidator(config)
    results = validator.run(
        model_fn,
        df_all_gamelogs, df_teams, lines_df
    )

    logger.info(f"Generated {len(results.predictions)} predictions")

    # 9. Calibration analysis
    logger.info("Analyzing calibration...")
    analyzer = CalibrationAnalyzer(results, n_bins=10)
    analyzer.analyze_all(by_stat=True, by_model=True)

    # 10. Metrics (simulated betting at standard -110 / 1.91 odds, Kelly 1/4, min EV 5%)
    logger.info("Computing metrics...")
    calc = MetricsCalculator(results, lines_df=lines_df)
    metrics = calc.compute_all(
        kelly_frac=0.25,
        min_ev_threshold=0.05,
        default_odds=1.91,
        simulate_betting=True,
    )

    # 11. Generate report
    logger.info("Generating HTML report...")
    report_path = output_dir / f"backtest_multiseason_{val_season}_{date.today()}.html"
    report = BacktestReport.from_results(
        results,
        lines_df=lines_df,
        odds_df=None,
        output_path=report_path,
        min_ev_threshold=0.05,
        default_odds=1.91,
        simulate_betting=True,
    )

    # 12. Print summary
    print("\n" + "=" * 60)
    print(f"MULTI-SEASON BACKTEST SUMMARY (FULL INTEGRATION)")
    print(f"Train: {', '.join(train_seasons)} | Val: {val_season}")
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
              f"HitOver={m.hit_rate_over*100:.1f}%, Brier={m.brier_over:.4f}, ECE={m.ece_over:.4f}")

    overall_bet = metrics.overall.get("betting")
    if overall_bet and overall_bet.get("n_bets", 0) > 0:
        print("\nBetting Simulation (-110 / 1.91 odds, Kelly 1/4, min EV 5%):")
        print(
            f"  OVERALL: Bets={overall_bet['n_bets']}, "
            f"HitRate={overall_bet['hit_rate']*100:.1f}%, "
            f"ROI={overall_bet['roi_percent']:+.2f}%, "
            f"Profit={overall_bet['profit_units']:+.1f}U, "
            f"Sharpe={overall_bet['sharpe_ratio']:.2f}, "
            f"MaxDD={overall_bet['max_drawdown_pct']:.1f}%"
        )
        for stat, m in metrics.by_stat.items():
            b = m.betting
            if b is not None and b.n_bets > 0:
                print(
                    f"  {stat:7s}: Bets={b.n_bets}, "
                    f"HitRate={b.hit_rate*100:.1f}%, "
                    f"ROI={b.roi_percent:+.2f}%, "
                    f"Profit={b.profit_units:+.1f}U, "
                    f"Sharpe={b.sharpe_ratio:.2f}, "
                    f"MaxDD={b.max_drawdown_pct:.1f}%"
                )

    if metrics.by_threshold:
        print("\nBetting Breakdown by Confidence Threshold (-110 / 1.91 odds):")
        for row in metrics.by_threshold:
            print(
                f"  {row['label']:28s}: Bets={row['n_bets']:5d} ({row['pct_of_lines']:5.1f}%), "
                f"AvgP={row['avg_pred_prob']*100:4.1f}%, Hit={row['hit_rate']*100:5.1f}%, "
                f"ROI={row['roi_percent']:+6.2f}%, Profit={row['profit_units']:+7.1f}U, "
                f"Sharpe={row['sharpe_ratio']:5.2f}, MaxDD={row['max_drawdown_pct']:5.1f}%"
            )

    if metrics.by_stat_threshold:
        print("\nBy Stat x Confidence Threshold:")
        for stat, rows in metrics.by_stat_threshold.items():
            for row in rows:
                print(
                    f"  {stat:4s} | {row['label']:28s}: Bets={row['n_bets']:5d} ({row['pct_of_lines']:5.1f}%), "
                    f"Hit={row['hit_rate']*100:5.1f}%, ROI={row['roi_percent']:+6.2f}%, "
                    f"Profit={row['profit_units']:+7.1f}U"
                )

    if metrics.statistical_tests:
        print("\nStatistical Tests:")
        for test, res in metrics.statistical_tests.items():
            sig = "✓" if res.get("significant") or res.get("well_calibrated") else "✗"
            print(f"  {test}: {sig} {res}")

    print(f"\nReport saved to: {report_path}")
    print("=" * 60)

    return results, metrics, analyzer


def main():
    parser = argparse.ArgumentParser(description="Run multi-season NBA backtest with full integration")
    parser.add_argument("--train-seasons", nargs="+", default=["2022-23", "2023-24"],
                        help="Seasons to train on initially (e.g., 2022-23 2023-24)")
    parser.add_argument("--val-season", default="2024-25", help="Season to validate on")
    parser.add_argument("--stats", nargs="+", default=["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"])
    parser.add_argument("--output", default="backtest_output", help="Output directory")
    parser.add_argument("--min-train", type=int, default=500, help="Minimum training games")
    parser.add_argument("--step-days", type=int, default=30, help="Retrain frequency (days)")
    parser.add_argument("--cache-dir", default="data/cache/nba", help="Cache directory")
    parser.add_argument("--min-minutes", type=float, default=20.0, help="Minimum causal L10 avg minutes for rotation filter")
    args = parser.parse_args()

    run_backtest(
        train_seasons=args.train_seasons,
        val_season=args.val_season,
        stats=args.stats,
        output_dir=Path(args.output),
        min_train=args.min_train,
        step_days=args.step_days,
        cache_dir=Path(args.cache_dir),
        min_avg_minutes=args.min_minutes,
    )


if __name__ == "__main__":
    import math
    main()
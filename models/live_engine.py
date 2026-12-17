"""
Unified Calibrated Prop Engine (Ridge + Opponent Defense + NegBin/Normal + Platt).

Pure NumPy + SciPy (zero scikit-learn dependency).
Shared by:
- app.py (Streamlit live analyzer)
- scripts/run_daily.py (automated daily pipeline)
- scripts/grade_live.py (offline logging from local caches)

Persists the daily trained bundle to disk (`models/saved/live_engine_<season>_<date>.pkl`)
so repeated Streamlit interactions load in <0.2s without retraining.
"""

from __future__ import annotations

import hashlib
import logging
import math
import pickle
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from .calibrator import ProbabilityCalibrator
from .factors import FactorCalibrator
from .projection_fast import FastProjectionModel

logger = logging.getLogger(__name__)

ALL_PROP_STATS = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]
COUNT_STATS = {"REB", "AST", "FG3M"}
MODEL_VERSION = "ridge_platt_v1"

MIN_LINES_CAL: dict[str, float] = {
    "PTS": 7.5,
    "REB": 3.5,
    "AST": 2.5,
    "FG3M": 1.5,
    "PRA": 15.5,
    "PR": 11.5,
    "PA": 10.5,
    "RA": 6.5,
}


def _parse_minutes_val(val) -> float:
    if pd.isna(val):
        return 0.0
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return 0.0
    try:
        return float(s)
    except Exception:
        return 0.0


_ENRICHED_COLS = {"MIN_NUM", "GAME_DATE_DT", "PRA", "PR", "PA", "RA", "LOC", "OPP_ABBR"}


def ensure_enriched_gamelogs(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure gamelogs DataFrame has MIN_NUM, GAME_DATE_DT, LOC, OPP_ABBR, and combo stats."""
    if df is None or df.empty:
        return pd.DataFrame()
    if (
        _ENRICHED_COLS.issubset(df.columns)
        and pd.api.types.is_datetime64_any_dtype(df["GAME_DATE_DT"])
        and pd.api.types.is_numeric_dtype(df["PTS"])
    ):
        return df
    out = df.copy()
    if "MIN_NUM" not in out.columns and "MIN" in out.columns:
        out["MIN_NUM"] = out["MIN"].apply(_parse_minutes_val)
    if "GAME_DATE_DT" not in out.columns and "GAME_DATE" in out.columns:
        out["GAME_DATE_DT"] = pd.to_datetime(out["GAME_DATE"], errors="coerce")
    elif "GAME_DATE_DT" in out.columns:
        out["GAME_DATE_DT"] = pd.to_datetime(out["GAME_DATE_DT"], errors="coerce")

    for col in ("PTS", "REB", "AST", "FG3M"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if {"PTS", "REB", "AST"}.issubset(out.columns):
        if "PRA" not in out.columns:
            out["PRA"] = out["PTS"] + out["REB"] + out["AST"]
        if "PR" not in out.columns:
            out["PR"] = out["PTS"] + out["REB"]
        if "PA" not in out.columns:
            out["PA"] = out["PTS"] + out["AST"]
        if "RA" not in out.columns:
            out["RA"] = out["REB"] + out["AST"]

    if "LOC" not in out.columns and "MATCHUP" in out.columns:
        out["LOC"] = out["MATCHUP"].apply(lambda x: "Local" if "vs." in str(x) else "Visitante")
    if "OPP_ABBR" not in out.columns and "MATCHUP" in out.columns:
        out["OPP_ABBR"] = out["MATCHUP"].apply(lambda x: str(x).split()[-1] if pd.notna(x) else "")

    return out


def _causal_balanced_median_line(series: pd.Series, window: int = 30, min_periods: int = 5) -> pd.Series:
    """Strictly causal half-point proxy line balanced around rolling median (for Platt calibration)."""
    vals = series.to_numpy(dtype=float)
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    for i in range(min_periods, n):
        w = vals[max(0, i - window) : i]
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


def _build_opp_rank_cache(df_teams: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Build opponent defensive rank lookup indexed by both TEAM_NAME and abbreviation."""
    if df_teams is None or df_teams.empty:
        return {}
    opp_col_map = {
        "PTS": "OPP_PTS", "REB": "OPP_REB", "AST": "OPP_AST",
        "FG3M": "OPP_FG3M", "PRA": "OPP_PRA", "PR": "OPP_PR",
        "PA": "OPP_PA", "RA": "OPP_RA",
    }
    full_to_abbr: dict[str, str] = {}
    try:
        from nba_api.stats.static import teams as nba_static_teams
        for t in nba_static_teams.get_teams():
            full_to_abbr[t["full_name"].lower()] = t["abbreviation"].upper()
    except Exception:
        pass

    ranks: dict[str, dict[str, float]] = {}
    for stat, opp_stat in opp_col_map.items():
        if opp_stat in df_teams.columns:
            df_sorted = df_teams.sort_values(opp_stat, ascending=True).reset_index(drop=True)
            stat_ranks: dict[str, float] = {}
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


def load_local_historical_gamelogs(
    cache_dir: Path = Path("data/cache/nba"),
    extra_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Load all cached historical parquet gamelogs from disk (0 API calls) and optionally merge extra_df."""
    dfs: list[pd.DataFrame] = []
    if cache_dir.exists():
        for pq in sorted(cache_dir.glob("gamelog_*_P.parquet")):
            try:
                df = pd.read_parquet(pq)
                if not df.empty:
                    dfs.append(ensure_enriched_gamelogs(df))
            except Exception as e:
                logger.warning(f"Could not read {pq}: {e}")

    if extra_df is not None and not extra_df.empty:
        dfs.append(ensure_enriched_gamelogs(extra_df))

    if not dfs:
        return pd.DataFrame()

    df_all = pd.concat(dfs, ignore_index=True)
    if {"PLAYER_ID", "GAME_ID"}.issubset(df_all.columns):
        df_all = df_all.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"], keep="last")
    elif {"PLAYER_ID", "GAME_DATE_DT"}.issubset(df_all.columns):
        df_all = df_all.drop_duplicates(subset=["PLAYER_ID", "GAME_DATE_DT"], keep="last")

    df_all = df_all.dropna(subset=["GAME_DATE_DT"]).sort_values(["PLAYER_ID", "GAME_DATE_DT"]).reset_index(drop=True)
    return df_all


def load_local_team_metrics(cache_dir: Path = Path("data/cache/nba")) -> pd.DataFrame:
    """Fallback loader for cached team metrics parquet when live df_teams is empty."""
    if not cache_dir.exists():
        return pd.DataFrame()
    adv_files = sorted(cache_dir.glob("team_stats_*_Advanced_PerGame.parquet"), reverse=True)
    for adv_p in adv_files:
        season_tag = adv_p.name.replace("team_stats_", "").replace("_Advanced_PerGame.parquet", "")
        opp_p = cache_dir / f"team_stats_{season_tag}_Opponent_PerGame.parquet"
        if opp_p.exists():
            try:
                adv = pd.read_parquet(adv_p)[
                    ["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]
                ]
                opp = pd.read_parquet(opp_p)[["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]
                df = adv.merge(opp, on="TEAM_ID")
                df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
                df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
                df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
                df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]
                return df
            except Exception as e:
                logger.warning(f"Failed reading local team metrics {season_tag}: {e}")
    return pd.DataFrame()


def compute_gamelogs_fingerprint(cache_dir: Path = Path("data/cache/nba")) -> str:
    """Compute a fast (<1ms) SHA-256 fingerprint from stat metadata of local gamelog parquets."""
    if not cache_dir.exists():
        return "empty"
    h = hashlib.sha256()
    files = sorted(cache_dir.glob("gamelog_*_P.parquet"))
    if not files:
        return "empty"
    for pq in files:
        try:
            st = pq.stat()
            h.update(f"{pq.name}:{st.st_size}:{st.st_mtime_ns}|".encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:16]


def get_persistent_engine_path(
    season: str,
    save_dir: Path = Path("data/cache"),
    train_cutoff_date: Optional[str | pd.Timestamp] = None,
) -> Path:
    """Return stable disk path for the trained Ridge+Platt bundle (does not change at midnight)."""
    season_slug = str(season).replace("-", "_")
    cutoff_tag = f"_before_{pd.Timestamp(train_cutoff_date).strftime('%Y-%m-%d')}" if train_cutoff_date else ""
    return save_dir / f"ridge_platt_{season_slug}{cutoff_tag}.pkl"


class LivePropEngine:
    """
    Production-ready calibrated projection & probability engine.
    - Base projection: FastProjectionModel (RidgeCV in NumPy)
    - Contextual delta: opponent defensive rank from FactorCalibrator (no double counting)
    - Probability: NegBin/Poisson (REB/AST/FG3M) or Normal (PTS/combos) centered on projection
    - Calibration: Platt scaling (LogisticRegression in SciPy over log-odds)
    """

    def __init__(
        self,
        models: dict[str, FastProjectionModel],
        factor_calibrator: FactorCalibrator,
        prob_calibrator: ProbabilityCalibrator,
        opp_rank_cache: dict[str, dict[str, float]],
        season: str,
        trained_date: str,
        stats: list[str] = None,
        model_version: str = MODEL_VERSION,
        max_train_game_date: Optional[str] = None,
        gamelogs_fingerprint: Optional[str] = None,
    ):
        self.models = models
        self.factor_calibrator = factor_calibrator
        self.prob_calibrator = prob_calibrator
        self.opp_rank_cache = opp_rank_cache
        self.season = season
        self.trained_date = trained_date
        self.stats = stats or list(models.keys())
        self.model_version = model_version
        self.max_train_game_date = max_train_game_date
        self.gamelogs_fingerprint = gamelogs_fingerprint

    def is_gamelogs_stale(self, cache_dir: Path = Path("data/cache/nba")) -> bool:
        """Fast (<1ms) check whether local gamelog parquets changed since this engine was trained."""
        disk_fp = compute_gamelogs_fingerprint(cache_dir)
        if disk_fp == "empty":
            return False
        return (not self.gamelogs_fingerprint) or (self.gamelogs_fingerprint != disk_fp)

    def update_team_metrics(self, df_teams: pd.DataFrame):
        """Refresh opponent defensive rank lookup from latest team metrics."""
        if df_teams is not None and not df_teams.empty:
            self.opp_rank_cache = _build_opp_rank_cache(df_teams)

    def _get_opp_rank(self, stat: str, opponent: str) -> float:
        if not opponent:
            return 15.0
        stat_ranks = self.opp_rank_cache.get(stat, {})
        opp_clean = str(opponent).strip()
        if opp_clean in stat_ranks:
            return float(stat_ranks[opp_clean])
        opp_upper = opp_clean.upper()
        if opp_upper in stat_ranks:
            return float(stat_ranks[opp_upper])
        opp_lower = opp_clean.lower()
        for k, rank in stat_ranks.items():
            if opp_lower in k.lower() or k.lower() in opp_lower:
                return float(rank)
        return 15.0

    def _compute_raw_prob_over(
        self,
        stat: str,
        proj: float,
        line: float,
        recent_vals: np.ndarray,
    ) -> tuple[float, float, str]:
        """Compute centered P(Y > line), effective std_dev, and distribution label."""
        train_rmse = 5.0
        if stat in self.models:
            train_rmse = max(float(self.models[stat].train_metrics_.get("train_rmse", 5.0)), 0.5)

        if len(recent_vals) >= 8:
            player_var = float(np.var(recent_vals, ddof=1))
            blend_var = 0.6 * player_var + 0.4 * (train_rmse ** 2)
        else:
            blend_var = train_rmse ** 2

        sigma = max(math.sqrt(max(blend_var, 1e-4)), 0.5)

        if stat in COUNT_STATS:
            mu = max(float(proj), 0.1)
            k_thresh = math.floor(line)
            if blend_var > mu + 1e-4:
                r = (mu ** 2) / (blend_var - mu)
                p = r / (r + mu)
                prob_over = float(1.0 - scipy_stats.nbinom.cdf(k_thresh, r, p))
                dist_name = "NegBin + Platt"
            else:
                prob_over = float(1.0 - scipy_stats.poisson.cdf(k_thresh, mu))
                dist_name = "Poisson + Platt"
        else:
            prob_over = 1.0 - 0.5 * (1.0 + math.erf((line - proj) / (sigma * math.sqrt(2.0))))
            dist_name = "Normal + Platt"

        return float(np.clip(prob_over, 0.01, 0.99)), sigma, dist_name

    def predict_prop(
        self,
        player_hist: pd.DataFrame,
        stat_col: str,
        line: float,
        is_home: bool,
        opponent: str = "",
        target_date: Optional[pd.Timestamp] = None,
        usage_boost: float = 1.0,
    ) -> dict:
        """
        Generate calibrated projection and Over/Under probabilities for one player prop.
        """
        hist = ensure_enriched_gamelogs(player_hist)
        if hist.empty or stat_col not in hist.columns:
            return {
                "proj": float(line),
                "base_proj": float(line),
                "std_dev": 1.0,
                "dist_name": "Fallback",
                "prob_over": 0.5,
                "prob_under": 0.5,
                "opp_adj": 0.0,
                "opp_rank": 15.0,
                "model_version": self.model_version,
            }

        target_ts = pd.Timestamp(target_date) if target_date is not None else pd.Timestamp(date.today())
        hist_sorted = hist if hist["GAME_DATE_DT"].is_monotonic_increasing else hist.sort_values("GAME_DATE_DT")

        # Base projection from Ridge model (or weighted mean fallback if <5 prior games)
        if stat_col in self.models and len(hist_sorted) >= 5:
            model = self.models[stat_col]
            feats = model.extract_latest_features(hist_sorted, target_ts, is_home=bool(is_home))
            base_proj = float(model.predict_from_features([feats])[0])
        else:
            base_proj = float(hist_sorted[stat_col].tail(10).mean())

        # Non-overlapping contextual delta: ONLY opponent defensive rank
        opp_rank = self._get_opp_rank(stat_col, opponent)
        opp_adj = 0.0
        if self.factor_calibrator is not None and stat_col in self.factor_calibrator.coefficients:
            coef = self.factor_calibrator.coefficients[stat_col]
            if abs(coef.opp_def_rank_coef) > 1e-8:
                opp_adj = float(coef.opp_def_rank_coef * (opp_rank - 15.0))

        proj_final = max(0.0, (base_proj + opp_adj) * float(usage_boost))

        # Centered raw probability
        recent_vals = hist_sorted[stat_col].tail(50).dropna().to_numpy(dtype=float)
        prob_over, std_dev, dist_name = self._compute_raw_prob_over(stat_col, proj_final, float(line), recent_vals)

        # Apply Platt calibration if available for this stat
        if self.prob_calibrator is not None and len(self.prob_calibrator.calibrators) > 0:
            key = f"{stat_col}_default_OVER"
            if key in self.prob_calibrator.calibrators:
                try:
                    cal = self.prob_calibrator.predict(
                        np.array([prob_over], dtype=float),
                        stat=stat_col,
                        model="default",
                        side="OVER",
                    )
                    if cal is not None and len(cal) > 0:
                        prob_over = float(np.clip(cal[0], 0.01, 0.99))
                except Exception as e:
                    logger.debug(f"Platt predict failed for {stat_col}: {e}")

        return {
            "proj": proj_final,
            "base_proj": base_proj,
            "std_dev": std_dev,
            "dist_name": dist_name,
            "prob_over": prob_over,
            "prob_under": 1.0 - prob_over,
            "opp_adj": opp_adj,
            "opp_rank": opp_rank,
            "model_version": self.model_version,
        }

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "models": self.models,
                    "factor_calibrator": self.factor_calibrator,
                    "prob_calibrator": self.prob_calibrator,
                    "opp_rank_cache": self.opp_rank_cache,
                    "season": self.season,
                    "trained_date": self.trained_date,
                    "stats": self.stats,
                    "model_version": self.model_version,
                    "max_train_game_date": self.max_train_game_date,
                    "gamelogs_fingerprint": self.gamelogs_fingerprint,
                },
                f,
            )

    @classmethod
    def load(cls, path: Path) -> "LivePropEngine":
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(
            models=data["models"],
            factor_calibrator=data["factor_calibrator"],
            prob_calibrator=data["prob_calibrator"],
            opp_rank_cache=data["opp_rank_cache"],
            season=data["season"],
            trained_date=data["trained_date"],
            stats=data["stats"],
            model_version=data.get("model_version", MODEL_VERSION),
            max_train_game_date=data.get("max_train_game_date"),
            gamelogs_fingerprint=data.get("gamelogs_fingerprint"),
        )

    @classmethod
    def train(
        cls,
        df_gamelogs: pd.DataFrame,
        df_teams: pd.DataFrame,
        season: str,
        stats: Optional[list[str]] = None,
        min_games: int = 10,
        train_cutoff_date: Optional[str | pd.Timestamp] = None,
    ) -> "LivePropEngine":
        """Train Ridge models, opponent FactorCalibrator, and Platt ProbabilityCalibrator."""
        stats = stats or ALL_PROP_STATS
        df_all = ensure_enriched_gamelogs(df_gamelogs)
        if df_all.empty:
            raise ValueError("No gamelogs available to train LivePropEngine")

        df_all = df_all.dropna(subset=["GAME_DATE_DT"]).sort_values("GAME_DATE_DT").reset_index(drop=True)
        if train_cutoff_date is not None:
            cutoff_ts = pd.Timestamp(train_cutoff_date)
            df_all = df_all[df_all["GAME_DATE_DT"] < cutoff_ts].reset_index(drop=True)
            if df_all.empty:
                raise ValueError(f"No gamelogs strictly before train_cutoff_date={cutoff_ts.date()}")

        max_game_str = str(pd.Timestamp(df_all["GAME_DATE_DT"].max()).date())
        opp_rank_cache = _build_opp_rank_cache(df_teams)

        # 1. Calibrate contextual factors (we use opp_def_rank_coef at inference)
        factor_cal = FactorCalibrator(stats=stats)
        factor_cal.calibrate(df_all, df_teams, min_games=20)

        # 2. Temporal 70/30 split to pre-fit Platt probability calibrator causally
        split_idx = int(len(df_all) * 0.7)
        df_cal_train = df_all.iloc[:split_idx]
        val_start_date = df_all.iloc[split_idx]["GAME_DATE_DT"]

        cal_models: dict[str, FastProjectionModel] = {}
        for stat in stats:
            if stat not in df_cal_train.columns:
                continue
            try:
                m = FastProjectionModel(stat=stat, model_type="ridge", min_games=min_games)
                m.fit(df_cal_train, df_teams)
                cal_models[stat] = m
            except Exception as e:
                logger.warning(f"Calibration pre-train failed for {stat}: {e}")

        temp_engine = cls(
            models=cal_models,
            factor_calibrator=factor_cal,
            prob_calibrator=ProbabilityCalibrator(method="platt"),
            opp_rank_cache=opp_rank_cache,
            season=season,
            trained_date=date.today().isoformat(),
            stats=stats,
        )

        # Build out-of-sample calibration pairs using causal balanced-median lines on rotation players
        df_by_player = df_all.sort_values(["PLAYER_ID", "GAME_DATE_DT"]).reset_index(drop=True)
        min_col = "MIN_NUM" if "MIN_NUM" in df_by_player.columns else "MIN"
        if min_col in df_by_player.columns:
            df_by_player["_min_l10"] = df_by_player.groupby("PLAYER_ID")[min_col].transform(
                lambda x: x.shift(1).rolling(10, min_periods=5).mean()
            )
        else:
            df_by_player["_min_l10"] = 30.0

        player_groups = {pid: grp for pid, grp in df_by_player.groupby("PLAYER_ID", sort=False)}
        prob_cal = ProbabilityCalibrator(method="platt", cv_splits=5)

        for stat in stats:
            if stat not in cal_models or stat not in df_by_player.columns:
                continue
            proxy_lines = df_by_player.groupby("PLAYER_ID", group_keys=False)[stat].apply(
                _causal_balanced_median_line, window=30, min_periods=5
            )
            min_l = MIN_LINES_CAL.get(stat, 0.5)
            cand_mask = (
                (df_by_player["GAME_DATE_DT"] >= val_start_date)
                & df_by_player[stat].notna()
                & proxy_lines.notna()
                & (df_by_player["_min_l10"] >= 20.0)
                & (proxy_lines >= min_l)
            )
            cand_df = df_by_player.loc[cand_mask, ["PLAYER_ID", "GAME_DATE_DT", "LOC", "OPP_ABBR", stat]].copy()
            cand_df["proxy_line"] = proxy_lines.loc[cand_mask].values
            if len(cand_df) > 800:
                cand_df = cand_df.sample(n=800, random_state=42)

            probs_list = []
            hits_list = []
            for row in cand_df.itertuples(index=False):
                pid = row.PLAYER_ID
                gdate = row.GAME_DATE_DT
                p_full = player_groups.get(pid)
                if p_full is None:
                    continue
                p_hist = p_full[p_full["GAME_DATE_DT"] < gdate]
                if len(p_hist) < min_games:
                    continue
                line_val = float(row.proxy_line)
                actual_val = float(getattr(row, stat))
                res = temp_engine.predict_prop(
                    player_hist=p_hist,
                    stat_col=stat,
                    line=line_val,
                    is_home=(row.LOC == "Local"),
                    opponent=row.OPP_ABBR,
                    target_date=gdate,
                )
                probs_list.append(res["prob_over"])
                hits_list.append(1.0 if actual_val > line_val else 0.0)

            if len(probs_list) >= 30:
                prob_cal.fit(
                    np.array(probs_list, dtype=float),
                    np.array(hits_list, dtype=float),
                    stat=stat,
                    model="default",
                    side="OVER",
                )

        # 3. Train final Ridge models on 100% of available gamelogs
        final_models: dict[str, FastProjectionModel] = {}
        for stat in stats:
            if stat not in df_all.columns:
                continue
            try:
                m = FastProjectionModel(stat=stat, model_type="ridge", min_games=min_games)
                m.fit(df_all, df_teams)
                final_models[stat] = m
            except Exception as e:
                logger.warning(f"Final train failed for {stat}: {e}")

        return cls(
            models=final_models,
            factor_calibrator=factor_cal,
            prob_calibrator=prob_cal,
            opp_rank_cache=opp_rank_cache,
            season=season,
            trained_date=date.today().isoformat(),
            stats=stats,
            max_train_game_date=max_game_str,
        )

    @classmethod
    def load_or_train(
        cls,
        season: str,
        df_teams: Optional[pd.DataFrame] = None,
        df_current_logs: Optional[pd.DataFrame] = None,
        cache_dir: Path = Path("data/cache/nba"),
        save_dir: Path = Path("data/cache"),
        stats: Optional[list[str]] = None,
        force_retrain: bool = False,
        train_cutoff_date: Optional[str | pd.Timestamp] = None,
        auto_retrain_on_stale: bool = False,
    ) -> "LivePropEngine":
        """
        Load persistent Ridge+Platt engine from disk in milliseconds without retraining.
        Only trains when `force_retrain=True`, no saved bundle exists, or `auto_retrain_on_stale=True`
        and the gamelogs fingerprint changed.
        """
        disk_fp = compute_gamelogs_fingerprint(cache_dir)
        save_path = get_persistent_engine_path(
            season=season, save_dir=save_dir, train_cutoff_date=train_cutoff_date
        )

        # 1. Fast-path: load persistent disk bundle (<5ms, zero parquet reads)
        if save_path.exists() and not force_retrain:
            try:
                engine = cls.load(save_path)
                if (
                    auto_retrain_on_stale
                    and train_cutoff_date is None
                    and disk_fp != "empty"
                    and engine.gamelogs_fingerprint != disk_fp
                ):
                    logger.info("Gamelogs fingerprint changed; retraining engine (auto_retrain_on_stale=True)...")
                    force_retrain = True
                if not force_retrain:
                    if df_teams is not None and not df_teams.empty:
                        engine.update_team_metrics(df_teams)
                    return engine
            except Exception as e:
                logger.warning(f"Failed to load cached engine {save_path}: {e}. Retraining...")

        # 2. Migration fast-path: reuse most recent legacy models/saved/live_engine_{season}_*.pkl
        if not force_retrain and train_cutoff_date is None:
            legacy_dir = Path("models/saved")
            if legacy_dir.exists():
                legacy_candidates = sorted(
                    [
                        p for p in legacy_dir.glob(f"live_engine_{season}_*.pkl")
                        if "_before_" not in p.name
                    ],
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for leg_path in legacy_candidates:
                    try:
                        engine = cls.load(leg_path)
                        if df_teams is not None and not df_teams.empty:
                            engine.update_team_metrics(df_teams)
                        # Persist promoted bundle to the new stable path for instant future loads
                        try:
                            engine.save(save_path)
                        except Exception:
                            pass
                        return engine
                    except Exception:
                        continue

        # 3. Full training path (first-ever run or explicit force_retrain)
        df_all = load_local_historical_gamelogs(cache_dir=cache_dir, extra_df=df_current_logs)
        teams_use = df_teams if (df_teams is not None and not df_teams.empty) else load_local_team_metrics(cache_dir)
        engine = cls.train(df_all, teams_use, season=season, stats=stats, train_cutoff_date=train_cutoff_date)
        engine.gamelogs_fingerprint = disk_fp
        try:
            engine.save(save_path)
        except Exception as e:
            logger.warning(f"Could not save engine to {save_path}: {e}")
        return engine

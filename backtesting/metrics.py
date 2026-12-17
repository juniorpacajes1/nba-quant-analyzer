"""
Backtesting Metrics for NBA Prop Models.

Comprehensive metrics for evaluating model performance:
- Probabilistic: Brier Score, Log Loss, Calibration Error (ECE/MCE)
- Point prediction: MAE, RMSE, Bias, Correlation
- Betting: ROI, Hit Rate, EV vs Realized, Kelly Performance
- Per-grade analysis (A+/A/B/C/PASS)
- Statistical significance tests
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .walkforward import WalkForwardResults


@dataclass
class BettingMetrics:
    """Betting-specific performance metrics."""
    n_bets: int
    hit_rate: float
    avg_odds: float
    roi_percent: float
    profit_units: float
    sharpe_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    kelly_fraction: float
    kelly_profit: float
    kelly_roi: float
    clv_percent: float  # Closing Line Value
    ev_vs_realized_gap: float  # Mean(EV_pred - EV_realized)

    def to_dict(self) -> dict:
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in self.__dict__.items()}


@dataclass
class GradeMetrics:
    """Metrics broken down by grade (A+/A/B/C/PASS)."""
    grade: str
    n_picks: int
    hit_rate: float
    avg_ev: float
    roi: float
    profit_units: float
    avg_odds: float
    calibration_ece: float
    brier_score: float

    def to_dict(self) -> dict:
        return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
                for k, v in self.__dict__.items()}


@dataclass
class StatMetrics:
    """Metrics broken down by statistic."""
    stat: str
    n_predictions: int
    mae: float
    rmse: float
    bias: float
    correlation: float
    brier_over: float
    brier_under: float
    log_loss_over: float
    ece_over: float
    hit_rate_over: float = 0.0
    hit_rate_under: float = 0.0
    betting: Optional[BettingMetrics] = None

    def to_dict(self) -> dict:
        d = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
             for k, v in self.__dict__.items() if k != "betting"}
        d["betting"] = self.betting.to_dict() if self.betting else None
        return d


@dataclass
class BacktestMetrics:
    """Complete backtest metrics container."""
    overall: dict
    by_stat: dict[str, StatMetrics]
    by_grade: dict[str, GradeMetrics]
    by_model: dict[str, dict]
    monthly: pd.DataFrame
    statistical_tests: dict
    by_threshold: list[dict] = field(default_factory=list)
    by_stat_threshold: dict[str, list[dict]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "overall": self.overall,
            "by_stat": {k: v.to_dict() for k, v in self.by_stat.items()},
            "by_grade": {k: v.to_dict() for k, v in self.by_grade.items()},
            "by_model": self.by_model,
            "monthly": self.monthly.to_dict(orient="records") if not self.monthly.empty else [],
            "statistical_tests": self.statistical_tests,
            "by_threshold": self.by_threshold,
            "by_stat_threshold": self.by_stat_threshold,
        }


class MetricsCalculator:
    """
    Calculate comprehensive backtesting metrics.

    Usage:
        calc = MetricsCalculator(results, lines_df, odds_df)
        metrics = calc.compute_all(bankroll=1000, kelly_frac=0.25)
    """

    def __init__(
        self,
        results: WalkForwardResults,
        lines_df: Optional[pd.DataFrame] = None,
        odds_df: Optional[pd.DataFrame] = None
    ):
        self.results = results
        self.lines_df = lines_df
        self.odds_df = odds_df
        self.df = results.to_dataframe()

    def compute_all(
        self,
        bankroll: float = 1000.0,
        kelly_frac: float = 0.25,
        min_ev_threshold: float = 0.0,
        grade_col: str = "grade",  # Column in lines_df with grade
        default_odds: float = 1.91,
        simulate_betting: bool = True,
    ) -> BacktestMetrics:
        """Compute all metrics."""
        # Ensure we have grade info
        if grade_col not in self.df.columns and self.lines_df is not None:
            self._merge_grades(grade_col)

        overall = self._compute_overall(
            bankroll, kelly_frac, min_ev_threshold, default_odds, simulate_betting
        )
        by_stat = self._compute_by_stat(
            bankroll, kelly_frac, min_ev_threshold, default_odds, simulate_betting
        )
        by_grade = self._compute_by_grade(
            bankroll, kelly_frac, min_ev_threshold, default_odds, simulate_betting
        )
        by_model = self._compute_by_model()
        monthly = self._compute_monthly()
        stat_tests = self._statistical_tests()

        by_threshold = []
        by_stat_threshold = {}
        if self.odds_df is not None or simulate_betting:
            prob_thresholds = [0.50, 0.55, 0.58, 0.60]
            by_threshold = self._compute_by_threshold(
                self.df, bankroll, kelly_frac, default_odds, prob_thresholds
            )
            for stat, gdf in self.df.groupby("stat"):
                by_stat_threshold[stat] = self._compute_by_threshold(
                    gdf, bankroll, kelly_frac, default_odds, prob_thresholds
                )

        return BacktestMetrics(
            overall=overall,
            by_stat=by_stat,
            by_grade=by_grade,
            by_model=by_model,
            monthly=monthly,
            statistical_tests=stat_tests,
            by_threshold=by_threshold,
            by_stat_threshold=by_stat_threshold,
        )

    def _merge_grades(self, grade_col: str):
        """Merge grade info from lines_df."""
        if self.lines_df is None:
            return
        # Check if grade_col exists in lines_df
        if grade_col not in self.lines_df.columns:
            return
        # Merge on game_date, player_id, stat, line
        merge_cols = ["game_date", "player_id", "stat", "line"]
        # Only merge if all merge columns exist
        if all(c in self.lines_df.columns for c in merge_cols):
            grade_df = self.lines_df[merge_cols + [grade_col]].drop_duplicates()
            self.df = self.df.merge(grade_df, on=merge_cols, how="left")

    def _compute_overall(
        self,
        bankroll: float,
        kelly_frac: float,
        min_ev: float,
        default_odds: float = 1.91,
        simulate_betting: bool = True,
    ) -> dict:
        df = self.df.copy()

        # Point prediction metrics
        mae = (df["actual"] - df["predicted"]).abs().mean()
        rmse = np.sqrt(((df["actual"] - df["predicted"]) ** 2).mean())
        bias = (df["predicted"] - df["actual"]).mean()
        corr = df["actual"].corr(df["predicted"])

        # Probabilistic metrics
        brier_over = df["brier_over"].mean()
        brier_under = df["brier_under"].mean()
        log_loss_over = df["log_loss_over"].mean()

        # Hit rates
        hit_rate_over = df["hit_over"].mean()
        hit_rate_under = df["hit_under"].mean()

        # Betting metrics (real odds or simulated at default_odds)
        betting = None
        if self.odds_df is not None or simulate_betting:
            betting = self._compute_betting_metrics(
                df, bankroll, kelly_frac, min_ev, default_odds=default_odds
            )

        return {
            "n_predictions": len(df),
            "n_unique_players": df["player_id"].nunique(),
            "n_unique_games": df["game_date"].nunique(),
            "stats_covered": df["stat"].nunique(),
            "date_range": f"{pd.Timestamp(df['game_date'].min()).date()} to {pd.Timestamp(df['game_date'].max()).date()}",
            "mae": float(mae),
            "rmse": float(rmse),
            "bias": float(bias),
            "correlation": float(corr),
            "brier_over": float(brier_over),
            "brier_under": float(brier_under),
            "log_loss_over": float(log_loss_over),
            "hit_rate_over": float(hit_rate_over),
            "hit_rate_under": float(hit_rate_under),
            "betting": betting.to_dict() if betting else None,
        }

    def _compute_by_stat(
        self,
        bankroll: float,
        kelly_frac: float,
        min_ev: float,
        default_odds: float = 1.91,
        simulate_betting: bool = True,
    ) -> dict[str, StatMetrics]:
        metrics = {}
        for stat, gdf in self.df.groupby("stat"):
            mae = (gdf["actual"] - gdf["predicted"]).abs().mean()
            rmse = np.sqrt(((gdf["actual"] - gdf["predicted"]) ** 2).mean())
            bias = (gdf["predicted"] - gdf["actual"]).mean()
            corr = gdf["actual"].corr(gdf["predicted"])
            brier_o = gdf["brier_over"].mean()
            brier_u = gdf["brier_under"].mean()
            ll_o = gdf["log_loss_over"].mean()
            hit_o = gdf["hit_over"].mean()
            hit_u = gdf["hit_under"].mean()

            # ECE for this stat
            ece_o = self._compute_ece(gdf["prob_over"], gdf["hit_over"])

            betting = None
            if self.odds_df is not None or simulate_betting:
                betting = self._compute_betting_metrics(
                    gdf, bankroll, kelly_frac, min_ev, default_odds=default_odds
                )

            metrics[stat] = StatMetrics(
                stat=stat,
                n_predictions=len(gdf),
                mae=float(mae),
                rmse=float(rmse),
                bias=float(bias),
                correlation=float(corr),
                brier_over=float(brier_o),
                brier_under=float(brier_u),
                log_loss_over=float(ll_o),
                ece_over=float(ece_o),
                hit_rate_over=float(hit_o),
                hit_rate_under=float(hit_u),
                betting=betting
            )
        return metrics

    def _compute_by_grade(
        self,
        bankroll: float,
        kelly_frac: float,
        min_ev: float,
        default_odds: float = 1.91,
        simulate_betting: bool = True,
    ) -> dict[str, GradeMetrics]:
        if "grade" not in self.df.columns:
            return {}

        metrics = {}
        for grade, gdf in self.df.groupby("grade"):
            if pd.isna(grade):
                continue

            n = len(gdf)
            hit_rate = gdf["hit_over"].mean()  # Assuming OVER picks
            avg_ev = gdf.get("ev_over", pd.Series([0]*n)).mean() if "ev_over" in gdf.columns else 0

            betting = None
            if self.odds_df is not None or simulate_betting:
                betting = self._compute_betting_metrics(
                    gdf, bankroll, kelly_frac, min_ev, default_odds=default_odds
                )

            ece = self._compute_ece(gdf["prob_over"], gdf["hit_over"])
            brier = gdf["brier_over"].mean()

            metrics[str(grade)] = GradeMetrics(
                grade=str(grade),
                n_picks=n,
                hit_rate=float(hit_rate),
                avg_ev=float(avg_ev),
                roi=float(betting.roi_percent) if betting else 0.0,
                profit_units=float(betting.profit_units) if betting else 0.0,
                avg_odds=float(betting.avg_odds) if betting else 0.0,
                calibration_ece=float(ece),
                brier_score=float(brier)
            )
        return metrics

    def _compute_by_model(self) -> dict:
        if "model" not in self.df.columns:
            return {}

        result = {}
        for model, gdf in self.df.groupby("model"):
            result[model] = {
                "n": len(gdf),
                "mae": float((gdf["actual"] - gdf["predicted"]).abs().mean()),
                "rmse": float(np.sqrt(((gdf["actual"] - gdf["predicted"]) ** 2).mean())),
                "bias": float((gdf["predicted"] - gdf["actual"]).mean()),
                "brier_over": float(gdf["brier_over"].mean()),
                "ece_over": float(self._compute_ece(gdf["prob_over"], gdf["hit_over"])),
            }
        return result

    def _compute_monthly(self) -> pd.DataFrame:
        df = self.df.copy()
        df["month"] = df["game_date"].dt.to_period("M")

        rows = []
        for month, gdf in df.groupby("month"):
            rows.append({
                "month": str(month),
                "n": len(gdf),
                "mae": (gdf["actual"] - gdf["predicted"]).abs().mean(),
                "rmse": np.sqrt(((gdf["actual"] - gdf["predicted"]) ** 2).mean()),
                "bias": (gdf["predicted"] - gdf["actual"]).mean(),
                "brier_over": gdf["brier_over"].mean(),
                "hit_rate_over": gdf["hit_over"].mean(),
                "ece_over": self._compute_ece(gdf["prob_over"], gdf["hit_over"]),
            })
        return pd.DataFrame(rows)

    def _compute_betting_metrics(
        self,
        df: pd.DataFrame,
        bankroll: float,
        kelly_frac: float,
        min_ev: float,
        default_odds: float = 1.91,
        min_prob: Optional[float] = None,
    ) -> BettingMetrics:
        """
        Compute betting performance betting on the model's preferred side (OVER/UNDER)
        whenever predicted EV >= min_ev (or p_side >= min_prob when specified)
        at standard decimal odds (default 1.91 / -110).
        """
        if df.empty:
            return BettingMetrics(0, 0, default_odds, 0, 0, 0, 0, 0, kelly_frac, 0, 0, 0, 0)

        avg_odds = float(default_odds)
        b = avg_odds - 1.0  # Net profit per 1U staked on a win (0.91 at -110)

        prob_over = df["prob_over"].astype(float).values
        prob_under = df["prob_under"].astype(float).values
        bet_over = prob_over >= prob_under

        # Probability and outcome of the model's chosen side
        p_side = np.where(bet_over, prob_over, prob_under)
        hit_side = np.where(bet_over, df["hit_over"].values, df["hit_under"].values).astype(float)
        is_push = (df["actual"].values == df["line"].values)

        # Expected value per 1U staked at avg_odds
        ev_side = p_side * avg_odds - 1.0

        # Filter qualifying bets
        if min_prob is not None:
            qual_mask = p_side >= min_prob
        elif min_ev > 0:
            qual_mask = ev_side >= min_ev
        else:
            qual_mask = ev_side > 0.0

        n = int(qual_mask.sum())
        if n == 0:
            return BettingMetrics(0, 0.0, avg_odds, 0.0, 0.0, 0.0, 0.0, 0.0, kelly_frac, 0.0, 0.0, 0.0, 0.0)

        p_q = p_side[qual_mask]
        hits_q = hit_side[qual_mask]
        push_q = is_push[qual_mask]
        ev_q = ev_side[qual_mask]

        # Flat 1U returns per bet (0 on push, +b on win, -1 on loss)
        returns = np.where(push_q, 0.0, np.where(hits_q == 1.0, b, -1.0))

        non_push = ~push_q
        hit_rate = float(hits_q[non_push].mean()) if non_push.any() else 0.0
        profit_units = float(returns.sum())
        roi = float(returns.mean() * 100.0)

        # Fractional Kelly simulation (cap per-bet stake at 5% of bankroll for risk control)
        kelly_full = np.maximum(0.0, (b * p_q - (1.0 - p_q)) / b)
        kelly_pct = np.minimum(kelly_full * kelly_frac, 0.05)
        kelly_stakes = kelly_pct * bankroll
        kelly_pnl = kelly_stakes * returns
        kelly_profit = float(kelly_pnl.sum())
        total_kelly_staked = float(kelly_stakes.sum())
        kelly_roi = float((kelly_profit / total_kelly_staked) * 100.0) if total_kelly_staked > 0 else 0.0

        # Sharpe ratio (daily aggregated when game_date available)
        if "game_date" in df.columns:
            daily_df = pd.DataFrame({
                "game_date": df["game_date"].values[qual_mask],
                "ret": returns,
            })
            daily_ret = daily_df.groupby("game_date")["ret"].sum().values
            if len(daily_ret) > 1:
                sharpe = float(daily_ret.mean() / (daily_ret.std() + 1e-8) * np.sqrt(252))
            else:
                sharpe = float(returns.mean() / (returns.std() + 1e-8) * np.sqrt(252))
        else:
            sharpe = float(returns.mean() / (returns.std() + 1e-8) * np.sqrt(252))

        # Drawdown on bankroll curve (1U = 1% of starting bankroll)
        unit_size = bankroll * 0.01
        equity = bankroll + np.cumsum(returns * unit_size)
        peak = np.maximum(bankroll, np.maximum.accumulate(equity))
        dd_dollars = equity - peak
        dd_pct = (dd_dollars / peak) * 100.0
        max_dd = float(dd_dollars.min())
        max_dd_pct = float(dd_pct.min())

        # Gap between predicted EV (%) and realized ROI (%)
        ev_vs_realized_gap = float((ev_q.mean() - returns.mean()) * 100.0)

        return BettingMetrics(
            n_bets=n,
            hit_rate=hit_rate,
            avg_odds=avg_odds,
            roi_percent=roi,
            profit_units=profit_units,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            max_drawdown_pct=max_dd_pct,
            kelly_fraction=kelly_frac,
            kelly_profit=kelly_profit,
            kelly_roi=kelly_roi,
            clv_percent=0.0,  # Needs closing lines
            ev_vs_realized_gap=ev_vs_realized_gap,
        )

    def _compute_by_threshold(
        self,
        df: pd.DataFrame,
        bankroll: float,
        kelly_frac: float,
        default_odds: float,
        thresholds: list[float],
    ) -> list[dict]:
        """Compute betting metrics across increasing model probability / EV thresholds."""
        if df.empty:
            return []

        total_lines = len(df)
        prob_over = df["prob_over"].astype(float).values
        prob_under = df["prob_under"].astype(float).values
        p_side = np.maximum(prob_over, prob_under)

        rows = []
        for thr in thresholds:
            bm = self._compute_betting_metrics(
                df,
                bankroll=bankroll,
                kelly_frac=kelly_frac,
                min_ev=0.0,
                default_odds=default_odds,
                min_prob=thr,
            )
            min_ev_pct = (thr * default_odds - 1.0) * 100.0
            if thr <= 0.50:
                label = "All Picks (p >= 50%)"
            else:
                label = f"Prob >= {int(round(thr * 100))}% (EV >= {min_ev_pct:+.1f}%)"

            qual_mask = p_side >= thr
            avg_prob = float(p_side[qual_mask].mean()) if qual_mask.any() else 0.0

            rows.append({
                "label": label,
                "min_prob": float(thr),
                "min_ev_pct": float(min_ev_pct),
                "n_bets": int(bm.n_bets),
                "pct_of_lines": float(bm.n_bets / total_lines * 100.0) if total_lines > 0 else 0.0,
                "avg_pred_prob": avg_prob,
                "hit_rate": float(bm.hit_rate),
                "roi_percent": float(bm.roi_percent),
                "profit_units": float(bm.profit_units),
                "sharpe_ratio": float(bm.sharpe_ratio),
                "max_drawdown_pct": float(bm.max_drawdown_pct),
                "kelly_roi": float(bm.kelly_roi),
                "ev_vs_realized_gap": float(bm.ev_vs_realized_gap),
            })
        return rows

    def _compute_ece(self, probs: pd.Series, hits: pd.Series) -> float:
        """Expected Calibration Error (10 bins, uniform)."""
        probs = probs.values
        hits = hits.values.astype(float)
        mask = ~(np.isnan(probs) | np.isnan(hits))
        probs = probs[mask]
        hits = hits[mask]
        if len(probs) < 10:
            return 1.0

        n_bins = 10
        bin_edges = np.linspace(0, 1, n_bins + 1)
        ece = 0.0
        total = len(probs)

        for i in range(n_bins):
            mask = (probs >= bin_edges[i]) & (probs < bin_edges[i+1])
            if i == n_bins - 1:
                mask = (probs >= bin_edges[i]) & (probs <= bin_edges[i+1])
            count = mask.sum()
            if count > 0:
                mean_pred = probs[mask].mean()
                frac_pos = hits[mask].mean()
                ece += abs(mean_pred - frac_pos) * count / total
        return float(ece)

    def _statistical_tests(self) -> dict:
        """Run statistical significance tests."""
        results = {}

        # 1. Is bias significantly different from 0?
        bias = self.df["predicted"] - self.df["actual"]
        t_stat, p_val = stats.ttest_1samp(bias.dropna(), 0)
        results["bias_test"] = {
            "t_statistic": float(t_stat),
            "p_value": float(p_val),
            "significant": p_val < 0.05,
            "interpretation": "Model is unbiased" if p_val >= 0.05 else "Model has significant bias"
        }

        # 2. Are predictions correlated with actuals?
        corr = self.df["actual"].corr(self.df["predicted"])
        n = len(self.df)
        t_corr = corr * np.sqrt((n - 2) / (1 - corr**2))
        p_corr = 2 * (1 - stats.t.cdf(abs(t_corr), n - 2))
        results["correlation_test"] = {
            "correlation": float(corr),
            "t_statistic": float(t_corr),
            "p_value": float(p_corr),
            "significant": p_corr < 0.05
        }

        # 3. Calibration test (Hosmer-Lemeshow style)
        # Bin by predicted probability, test if observed = expected
        probs = self.df["prob_over"].values
        hits = self.df["hit_over"].values
        mask = ~(np.isnan(probs) | np.isnan(hits))
        probs = probs[mask]
        hits = hits[mask]

        if len(probs) >= 50:
            n_bins = 10
            bin_edges = np.linspace(0, 1, n_bins + 1)
            chi2 = 0.0
            dof = 0
            for i in range(n_bins):
                mask_b = (probs >= bin_edges[i]) & (probs < bin_edges[i+1])
                if i == n_bins - 1:
                    mask_b = (probs >= bin_edges[i]) & (probs <= bin_edges[i+1])
                n_b = mask_b.sum()
                if n_b >= 5:
                    obs = hits[mask_b].sum()
                    exp = probs[mask_b].sum()
                    chi2 += (obs - exp)**2 / (exp + 1e-8)
                    dof += 1
            if dof > 0:
                p_hl = 1 - stats.chi2.cdf(chi2, dof)
                results["hosmer_lemeshow"] = {
                    "chi2": float(chi2),
                    "dof": dof,
                    "p_value": float(p_hl),
                    "well_calibrated": p_hl >= 0.05
                }

        # 4. Brier score decomposition
        # Brier = Reliability + Resolution + Uncertainty
        # Reliability = ECE (approx)
        # Uncertainty = p(1-p) where p = base rate
        p_base = hits.mean()
        uncertainty = p_base * (1 - p_base)
        reliability = self._compute_ece(pd.Series(probs), pd.Series(hits))
        resolution = uncertainty - reliability + self.df["brier_over"].mean()  # Approx
        results["brier_decomposition"] = {
            "brier_score": float(self.df["brier_over"].mean()),
            "reliability": float(reliability),
            "resolution": float(resolution),
            "uncertainty": float(uncertainty),
        }

        return results
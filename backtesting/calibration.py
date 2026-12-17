"""
Calibration Analysis for Probabilistic Predictions.

Implements:
- Reliability diagrams (calibration curves)
- Isotonic regression calibration
- Platt scaling (logistic calibration)
- Expected Calibration Error (ECE) and Maximum Calibration Error (MCE)
- Binned calibration metrics
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from models.ml_math import (
    IsotonicRegression,
    LogisticRegression,
    calibration_curve,
)

from .walkforward import WalkForwardResults, PredictionRecord


@dataclass
class CalibrationResult:
    """Calibration analysis results for a single stat/model combination."""
    stat: str
    model: str
    n_samples: int
    ece: float  # Expected Calibration Error
    mce: float  # Maximum Calibration Error
    brier_score: float
    log_loss: float
    bins: pd.DataFrame  # Per-bin calibration data
    isotonic_calibrator: Optional[IsotonicRegression] = None
    platt_calibrator: Optional[LogisticRegression] = None

    def to_dict(self) -> dict:
        return {
            "stat": self.stat,
            "model": self.model,
            "n_samples": int(self.n_samples),
            "ece": float(self.ece),
            "mce": float(self.mce),
            "brier_score": float(self.brier_score),
            "log_loss": float(self.log_loss),
            "bins": self.bins.to_dict(orient="records"),
        }

    def save(self, filepath: Path):
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)


class CalibrationAnalyzer:
    """
    Analyze and improve calibration of probabilistic predictions.

    Usage:
        analyzer = CalibrationAnalyzer(results)
        cal_results = analyzer.analyze_all()
        calibrated_probs = analyzer.calibrate(predictions, method="isotonic")
    """

    def __init__(self, results: WalkForwardResults, n_bins: int = 10, strategy: str = "uniform"):
        self.results = results
        self.n_bins = n_bins
        self.strategy = strategy  # "uniform" or "quantile"
        self.calibration_results: dict[str, CalibrationResult] = {}
        self.calibrators: dict[str, tuple] = {}  # (stat, side) -> calibrator

    def analyze_all(self, by_stat: bool = True, by_model: bool = True) -> dict[str, CalibrationResult]:
        """Run calibration analysis across all predictions."""
        df = self.results.to_dataframe()

        group_cols = []
        if by_stat:
            group_cols.append("stat")
        if by_model:
            group_cols.append("model")

        if not group_cols:
            group_cols = ["stat"]

        for group_keys, group_df in df.groupby(group_cols):
            if isinstance(group_keys, str):
                group_keys = (group_keys,)
            stat = group_keys[0] if by_stat else "ALL"
            model = group_keys[1] if by_model and len(group_keys) > 1 else group_keys[0]

            # Analyze OVER predictions
            over_result = self._analyze_group(
                group_df, "prob_over", "hit_over", f"{stat}_OVER", model
            )
            self.calibration_results[f"{stat}_OVER_{model}"] = over_result

            # Analyze UNDER predictions
            under_result = self._analyze_group(
                group_df, "prob_under", "hit_under", f"{stat}_UNDER", model
            )
            self.calibration_results[f"{stat}_UNDER_{model}"] = under_result

        return self.calibration_results

    def _analyze_group(
        self,
        df: pd.DataFrame,
        prob_col: str,
        hit_col: str,
        name: str,
        model: str
    ) -> CalibrationResult:
        """Analyze calibration for a single group."""
        probs = df[prob_col].values
        hits = df[hit_col].values.astype(float)

        # Remove NaN
        mask = ~(np.isnan(probs) | np.isnan(hits))
        probs = probs[mask]
        hits = hits[mask]

        if len(probs) < 20:
            return CalibrationResult(
                stat=name, model=model, n_samples=len(probs),
                ece=1.0, mce=1.0, brier_score=1.0, log_loss=1.0,
                bins=pd.DataFrame()
            )

        # Binned calibration curve
        frac_pos, mean_pred = calibration_curve(
            hits, probs, n_bins=self.n_bins, strategy=self.strategy
        )

        # calibration_curve may return fewer bins than n_bins if some are empty
        # Compute actual bin edges that match the returned bins
        n_actual_bins = len(frac_pos)
        if self.strategy == "uniform":
            bin_edges = np.linspace(0, 1, self.n_bins + 1)
            # Only use edges for bins that have data
            bin_edges = bin_edges[:n_actual_bins + 1]
        else:
            bin_edges = np.quantile(probs, np.linspace(0, 1, self.n_bins + 1))
            bin_edges = bin_edges[:n_actual_bins + 1]

        bins_df = pd.DataFrame({
            "bin_lower": bin_edges[:-1],
            "bin_upper": bin_edges[1:],
            "mean_predicted": mean_pred,
            "fraction_positive": frac_pos,
            "count": [((probs >= bin_edges[i]) & (probs < bin_edges[i+1])).sum() for i in range(n_actual_bins)]
        })
        bins_df["abs_error"] = (bins_df["mean_predicted"] - bins_df["fraction_positive"]).abs()

        # Expected Calibration Error (weighted by bin count)
        total = bins_df["count"].sum()
        ece = (bins_df["abs_error"] * bins_df["count"] / total).sum()
        mce = bins_df["abs_error"].max()

        # Overall metrics
        brier = np.mean((probs - hits) ** 2)
        eps = 1e-15
        p_clipped = np.clip(probs, eps, 1 - eps)
        log_loss = -np.mean(hits * np.log(p_clipped) + (1 - hits) * np.log(1 - p_clipped))

        # Fit calibrators
        isotonic = IsotonicRegression(out_of_bounds="clip")
        isotonic.fit(probs, hits)

        # Platt scaling - handle single-class case
        platt = None
        unique_hits = np.unique(hits)
        if len(unique_hits) >= 2:
            platt = LogisticRegression(solver="lbfgs", max_iter=1000)
            platt.fit(probs.reshape(-1, 1), hits)

        return CalibrationResult(
            stat=name.split("_")[0],
            model=model,
            n_samples=len(probs),
            ece=ece,
            mce=mce,
            brier_score=brier,
            log_loss=log_loss,
            bins=bins_df,
            isotonic_calibrator=isotonic,
            platt_calibrator=platt,
        )

    def calibrate(
        self,
        probs: np.ndarray,
        stat: str,
        side: str = "OVER",  # "OVER" or "UNDER"
        method: str = "isotonic",
        model: str = "default"
    ) -> np.ndarray:
        """
        Apply calibration to new probabilities.

        Args:
            probs: Raw predicted probabilities
            stat: Statistic (PTS, REB, AST, etc.)
            side: "OVER" or "UNDER"
            method: "isotonic" or "platt"
            model: Model name (must match training)

        Returns:
            Calibrated probabilities
        """
        key = f"{stat}_{side}_{model}"
        if key not in self.calibration_results:
            # Try without model suffix
            key = f"{stat}_{side}_default"
        if key not in self.calibration_results:
            key = f"{stat}_{side}"

        if key not in self.calibration_results:
            logger.warning(f"No calibrator for {key}, returning raw probs")
            return probs

        cal_result = self.calibration_results[key]
        calibrator = cal_result.isotonic_calibrator if method == "isotonic" else cal_result.platt_calibrator

        if calibrator is None:
            return probs

        if method == "platt":
            return calibrator.predict_proba(probs.reshape(-1, 1))[:, 1]
        return calibrator.predict(probs)

    def plot_reliability_diagram(
        self,
        stat: str,
        side: str = "OVER",
        model: str = "default",
        title: Optional[str] = None
    ) -> go.Figure:
        """Plot reliability diagram (calibration curve) for a group."""
        key = f"{stat}_{side}_{model}"
        if key not in self.calibration_results:
            key = f"{stat}_{side}_default"
        if key not in self.calibration_results:
            key = f"{stat}_{side}"

        if key not in self.calibration_results:
            fig = go.Figure()
            fig.add_annotation(text=f"No calibration data for {key}", x=0.5, y=0.5, showarrow=False)
            return fig

        cr = self.calibration_results[key]
        bins = cr.bins

        fig = go.Figure()

        # Perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines", line=dict(color="gray", dash="dash", width=1),
            name="Perfect Calibration", showlegend=True
        ))

        # Model calibration
        fig.add_trace(go.Scatter(
            x=bins["mean_predicted"],
            y=bins["fraction_positive"],
            mode="lines+markers",
            marker=dict(size=10, color="blue"),
            line=dict(color="blue", width=2),
            name=f"{stat} {side} (ECE={cr.ece:.3f})",
            text=[f"Count: {int(c)}<br>Pred: {p:.3f}<br>Actual: {a:.3f}"
                  for c, p, a in zip(bins["count"], bins["mean_predicted"], bins["fraction_positive"])],
            hovertemplate="%{text}<extra></extra>"
        ))

        fig.update_layout(
            title=title or f"Reliability Diagram: {stat} {side} ({model})",
            xaxis_title="Mean Predicted Probability",
            yaxis_title="Fraction of Positives",
            template="plotly_dark",
            width=600, height=500,
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            legend=dict(x=0.02, y=0.98)
        )
        return fig

    def plot_all_reliability(self, stats: list[str] = None, side: str = "OVER") -> go.Figure:
        """Plot multiple reliability diagrams in subplot grid."""
        if stats is None:
            stats = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]

        n = len(stats)
        cols = min(4, n)
        rows = (n + cols - 1) // cols

        fig = go.Figure()

        for i, stat in enumerate(stats):
            key = f"{stat}_{side}_default"
            if key not in self.calibration_results:
                key = f"{stat}_{side}"
            if key not in self.calibration_results:
                continue

            cr = self.calibration_results[key]
            bins = cr.bins

            row = i // cols + 1
            col = i % cols + 1

            # Perfect line
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode="lines", line=dict(color="gray", dash="dash", width=1),
                showlegend=(i == 0), name="Perfect" if i == 0 else None,
                xaxis=f"x{row}{col}" if rows * cols > 1 else "x",
                yaxis=f"y{row}{col}" if rows * cols > 1 else "y"
            ))

            # Model
            fig.add_trace(go.Scatter(
                x=bins["mean_predicted"],
                y=bins["fraction_positive"],
                mode="lines+markers",
                marker=dict(size=6),
                line=dict(width=2),
                name=f"{stat} (ECE={cr.ece:.3f})",
                xaxis=f"x{row}{col}" if rows * cols > 1 else "x",
                yaxis=f"y{row}{col}" if rows * cols > 1 else "y"
            ))

        fig.update_layout(
            title=f"Calibration Curves: All Stats ({side})",
            template="plotly_dark",
            height=300 * rows,
            showlegend=True
        )
        return fig


# For standalone usage
import logging
logger = logging.getLogger(__name__)
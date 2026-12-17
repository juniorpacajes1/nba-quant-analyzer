"""
Probability Calibration for Model Predictions.

Implements:
- Isotonic Regression (non-parametric, flexible)
- Platt Scaling (logistic, parametric)
- Temperature Scaling (for neural nets)
- Cross-validated calibration with proper train/val split
- Per-stat, per-model calibrators
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from .ml_math import (
    IsotonicRegression,
    LogisticRegression,
    TimeSeriesSplit,
    calibration_curve,
)

logger = logging.getLogger(__name__)


@dataclass
class CalibratorResult:
    """Result of calibration on a validation set."""
    method: str  # "isotonic", "platt", "temperature"
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    logloss_before: float
    logloss_after: float
    n_samples: int


class ProbabilityCalibrator:
    """
    Calibrates predicted probabilities to match observed frequencies.

    Uses time-series aware splits to avoid lookahead bias.
    Fits separate calibrators per stat and per model.
    """

    def __init__(
        self,
        method: str = "isotonic",  # "isotonic", "platt", "temperature"
        n_bins: int = 10,
        cv_splits: int = 5
    ):
        self.method = method
        self.n_bins = n_bins
        self.cv_splits = cv_splits
        self.calibrators: dict[str, object] = {}  # (stat, model, side) -> calibrator
        self.results: dict[str, CalibratorResult] = {}

    def fit(
        self,
        probs: np.ndarray,
        outcomes: np.ndarray,
        stat: str,
        model: str = "default",
        side: str = "OVER"  # "OVER" or "UNDER"
    ) -> CalibratorResult:
        """
        Fit calibrator on (prob, outcome) pairs.

        Args:
            probs: Predicted probabilities (0-1)
            outcomes: Binary outcomes (0/1)
            stat: Stat name
            model: Model identifier
            side: "OVER" or "UNDER"

        Returns:
            CalibratorResult with before/after metrics
        """
        key = f"{stat}_{model}_{side}"

        # Remove NaN
        mask = ~(np.isnan(probs) | np.isnan(outcomes))
        probs = probs[mask]
        outcomes = outcomes[mask].astype(float)

        if len(probs) < 20:
            logger.warning(f"Insufficient data for calibration {key}: {len(probs)} samples")
            return CalibratorResult(
                method=self.method, ece_before=1, ece_after=1,
                brier_before=1, brier_after=1,
                logloss_before=1, logloss_after=1, n_samples=len(probs)
            )

        # Before metrics
        ece_before = self._compute_ece(probs, outcomes)
        brier_before = np.mean((probs - outcomes) ** 2)
        eps = 1e-15
        p_clip = np.clip(probs, eps, 1 - eps)
        logloss_before = -np.mean(outcomes * np.log(p_clip) + (1 - outcomes) * np.log(1 - p_clip))

        # Fit calibrator
        if self.method == "isotonic":
            calibrator = IsotonicRegression(out_of_bounds="clip")
            calibrator.fit(probs, outcomes)
        elif self.method == "platt":
            # Canonical Platt scaling on log-odds: sigmoid(a * logit(p) + b)
            p_safe = np.clip(probs, 1e-6, 1.0 - 1e-6)
            logits = np.log(p_safe / (1.0 - p_safe)).reshape(-1, 1)
            calibrator = LogisticRegression(solver="lbfgs", max_iter=1000, C=1.0)
            calibrator.fit(logits, outcomes)
        elif self.method == "temperature":
            # Temperature scaling: find T that minimizes NLL
            calibrator = self._fit_temperature(probs, outcomes)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.calibrators[key] = calibrator

        # After metrics (on same data - for reference only; use CV for true eval)
        cal_probs = self.predict(probs, stat, model, side)
        ece_after = self._compute_ece(cal_probs, outcomes)
        brier_after = np.mean((cal_probs - outcomes) ** 2)
        p_clip = np.clip(cal_probs, eps, 1 - eps)
        logloss_after = -np.mean(outcomes * np.log(p_clip) + (1 - outcomes) * np.log(1 - p_clip))

        result = CalibratorResult(
            method=self.method,
            ece_before=ece_before, ece_after=ece_after,
            brier_before=brier_before, brier_after=brier_after,
            logloss_before=logloss_before, logloss_after=logloss_after,
            n_samples=len(probs)
        )
        self.results[key] = result

        logger.info(f"Calibrated {key}: ECE {ece_before:.4f} -> {ece_after:.4f}, "
                    f"Brier {brier_before:.4f} -> {brier_after:.4f}")
        return result

    def _fit_temperature(self, probs: np.ndarray, outcomes: np.ndarray) -> float:
        """Fit temperature scaling parameter T."""
        # For binary classification, temperature scaling on logits
        logits = np.log(np.clip(probs / (1 - probs), 1e-8, 1e8))

        def nll(T):
            scaled_logits = logits / T
            scaled_probs = 1 / (1 + np.exp(-scaled_logits))
            p_clip = np.clip(scaled_probs, 1e-15, 1 - 1e-15)
            return -np.mean(outcomes * np.log(p_clip) + (1 - outcomes) * np.log(1 - p_clip))

        from scipy.optimize import minimize_scalar
        result = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
        return float(result.x)

    def predict(
        self,
        probs: np.ndarray,
        stat: str,
        model: str = "default",
        side: str = "OVER"
    ) -> np.ndarray:
        """Apply calibration to new probabilities."""
        key = f"{stat}_{model}_{side}"

        if key not in self.calibrators:
            logger.warning(f"No calibrator for {key}, returning raw probs")
            return probs

        calibrator = self.calibrators[key]

        if self.method == "isotonic":
            return calibrator.predict(probs)
        elif self.method == "platt":
            p_safe = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
            logits = np.log(p_safe / (1.0 - p_safe)).reshape(-1, 1)
            return calibrator.predict_proba(logits)[:, 1]
        elif self.method == "temperature":
            T = calibrator
            logits = np.log(np.clip(probs / (1 - probs), 1e-8, 1e8))
            scaled_logits = logits / T
            return 1 / (1 + np.exp(-scaled_logits))

        return probs

    def fit_cv(
        self,
        df: pd.DataFrame,
        prob_col: str = "prob_over",
        outcome_col: str = "hit_over",
        stat_col: str = "stat",
        model_col: str = "model",
        date_col: str = "game_date"
    ) -> dict[str, CalibratorResult]:
        """
        Fit calibrators with time-series cross-validation.

        Returns average metrics across folds.
        """
        df = df.sort_values(date_col).reset_index(drop=True)

        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        all_results = {}

        for fold, (train_idx, val_idx) in enumerate(tscv.split(df)):
            train_df = df.iloc[train_idx]
            val_df = df.iloc[val_idx]

            # Fit on train, evaluate on val
            for (stat, model, side_val), group in train_df.groupby([stat_col, model_col, "side"]):
                key = f"{stat}_{model}_{side_val}"
                probs = group[prob_col].values
                outcomes = group[outcome_col].values

                if len(probs) < 20:
                    continue

                # Fit
                self.fit(probs, outcomes, stat, model, side_val)

                # Evaluate on val
                val_group = val_df[
                    (val_df[stat_col] == stat) &
                    (val_df[model_col] == model) &
                    (val_df["side"] == side_val)
                ]
                if len(val_group) > 0:
                    val_probs = self.predict(val_group[prob_col].values, stat, model, side_val)
                    val_outcomes = val_group[outcome_col].values
                    ece = self._compute_ece(val_probs, val_outcomes)
                    brier = np.mean((val_probs - val_outcomes) ** 2)

                    if key not in all_results:
                        all_results[key] = {"ece": [], "brier": [], "n": []}
                    all_results[key]["ece"].append(ece)
                    all_results[key]["brier"].append(brier)
                    all_results[key]["n"].append(len(val_group))

        # Average across folds
        cv_results = {}
        for key, vals in all_results.items():
            cv_results[key] = CalibratorResult(
                method=self.method,
                ece_before=0, ece_after=float(np.mean(vals["ece"])),
                brier_before=0, brier_after=float(np.mean(vals["brier"])),
                logloss_before=0, logloss_after=0,
                n_samples=sum(vals["n"])
            )

        return cv_results

    def _compute_ece(self, probs: np.ndarray, outcomes: np.ndarray) -> float:
        """Expected Calibration Error (uniform bins)."""
        n_bins = self.n_bins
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
                frac_pos = outcomes[mask].mean()
                ece += abs(mean_pred - frac_pos) * count / total
        return float(ece)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "method": self.method,
            "n_bins": self.n_bins,
            "calibrators": self.calibrators,
            "results": {k: v.__dict__ for k, v in self.results.items()}
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> "ProbabilityCalibrator":
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(method=data["method"], n_bins=data["n_bins"])
        obj.calibrators = data["calibrators"]
        obj.results = {k: CalibratorResult(**v) for k, v in data["results"].items()}
        return obj


# Convenience: Auto-calibrate from backtest results
def auto_calibrate_from_backtest(
    results_df: pd.DataFrame,
    method: str = "isotonic",
    n_bins: int = 10
) -> ProbabilityCalibrator:
    """
    Create and fit calibrators from backtest results DataFrame.

    Expected columns: prob_over, hit_over, stat, model, game_date
    """
    calibrator = ProbabilityCalibrator(method=method, n_bins=n_bins)
    cv_results = calibrator.fit_cv(results_df)
    return calibrator
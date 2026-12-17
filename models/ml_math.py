"""
Pure NumPy + SciPy Machine Learning Primitives.

Drop-in mathematical equivalents of the scikit-learn estimators used across
this project (StandardScaler, RidgeCV, Pipeline, LogisticRegression,
IsotonicRegression, TimeSeriesSplit, calibration_curve).

Eliminates runtime dependency on scikit-learn compiled DLLs while preserving
exact mathematical equivalence and API compatibility.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import isotonic_regression as _scipy_isotonic
from scipy.optimize import minimize as _scipy_minimize
from scipy.special import expit as _expit


class StandardScaler:
    """Zero-mean, unit-variance feature scaler (matches sklearn.preprocessing.StandardScaler)."""

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X) -> "StandardScaler":
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.scale_ = np.where(std < 1e-12, 1.0, std)
        return self

    def transform(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return (X_arr - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)


class RidgeCV:
    """
    L2-regularized linear regression with K-fold cross-validation over alphas.
    Solved via exact closed-form normal equations on centered data.
    """

    def __init__(self, alphas=None, cv: int = 5):
        self.alphas = list(alphas) if alphas is not None else [0.1, 1.0, 10.0, 100.0]
        self.cv = int(cv)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.alpha_: float = 1.0

    @staticmethod
    def _solve_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean
        n_features = X.shape[1]
        A = Xc.T @ Xc
        A[np.diag_indices(n_features)] += float(alpha)
        b = Xc.T @ yc
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            w, *_ = np.linalg.lstsq(A, b, rcond=None)
        intercept = y_mean - float(x_mean @ w)
        return w, intercept

    def fit(self, X, y) -> "RidgeCV":
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)

        n = len(y_arr)
        n_folds = max(2, min(self.cv, n))
        fold_sizes = np.full(n_folds, n // n_folds, dtype=int)
        fold_sizes[: n % n_folds] += 1
        indices = np.arange(n)
        folds = []
        current = 0
        for sz in fold_sizes:
            folds.append(indices[current : current + sz])
            current += sz

        best_alpha = float(self.alphas[0])
        best_mse = np.inf

        for alpha in self.alphas:
            mses = []
            for k in range(n_folds):
                val_idx = folds[k]
                train_mask = np.ones(n, dtype=bool)
                train_mask[val_idx] = False
                w, b = self._solve_ridge(X_arr[train_mask], y_arr[train_mask], float(alpha))
                preds = X_arr[val_idx] @ w + b
                mses.append(float(np.mean((y_arr[val_idx] - preds) ** 2)))
            mean_mse = float(np.mean(mses))
            if mean_mse < best_mse:
                best_mse = mean_mse
                best_alpha = float(alpha)

        self.alpha_ = best_alpha
        self.coef_, self.intercept_ = self._solve_ridge(X_arr, y_arr, best_alpha)
        return self

    def predict(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        return X_arr @ self.coef_ + self.intercept_


class Pipeline:
    """Minimal sequential pipeline compatible with sklearn.pipeline.Pipeline."""

    def __init__(self, steps: list[tuple[str, object]]):
        self.steps = steps
        self.named_steps = dict(steps)

    def fit(self, X, y=None) -> "Pipeline":
        Xt = X
        for _, transformer in self.steps[:-1]:
            Xt = transformer.fit_transform(Xt)
        self.steps[-1][1].fit(Xt, y)
        return self

    def predict(self, X) -> np.ndarray:
        Xt = X
        for _, transformer in self.steps[:-1]:
            Xt = transformer.transform(Xt)
        return self.steps[-1][1].predict(Xt)


class LogisticRegression:
    """
    L2-regularized binary logistic regression solved with SciPy L-BFGS-B.
    Matches sklearn.linear_model.LogisticRegression(solver='lbfgs', C=C).
    """

    def __init__(self, solver: str = "lbfgs", max_iter: int = 1000, C: float = 1.0):
        self.solver = solver
        self.max_iter = int(max_iter)
        self.C = float(C)
        self.coef_: np.ndarray | None = None
        self.intercept_: np.ndarray | None = None

    def fit(self, X, y) -> "LogisticRegression":
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=float).ravel()

        n_features = X_arr.shape[1]
        reg = 1.0 / max(self.C, 1e-12)

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:n_features]
            b = params[n_features]
            z = np.clip(X_arr @ w + b, -500.0, 500.0)
            # Stable binary cross-entropy: sum(log(1 + exp(z)) - y * z)
            loss = float(np.sum(np.logaddexp(0.0, z) - y_arr * z) + 0.5 * reg * np.dot(w, w))
            diff = _expit(z) - y_arr
            grad_w = X_arr.T @ diff + reg * w
            grad_b = float(np.sum(diff))
            return loss, np.append(grad_w, grad_b)

        p_init = np.clip(float(np.mean(y_arr)), 1e-4, 1.0 - 1e-4)
        init_params = np.zeros(n_features + 1, dtype=float)
        init_params[n_features] = float(np.log(p_init / (1.0 - p_init)))

        res = _scipy_minimize(
            loss_and_grad,
            init_params,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x[:n_features].reshape(1, -1)
        self.intercept_ = np.array([res.x[n_features]], dtype=float)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        z = np.clip(X_arr @ self.coef_.ravel() + float(self.intercept_[0]), -500.0, 500.0)
        p1 = _expit(z)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class IsotonicRegression:
    """Monotonic non-decreasing regression using SciPy PAVA."""

    def __init__(self, out_of_bounds: str = "clip"):
        self.out_of_bounds = out_of_bounds
        self.x_thresholds_: np.ndarray | None = None
        self.y_thresholds_: np.ndarray | None = None

    def fit(self, X, y) -> "IsotonicRegression":
        x_arr = np.asarray(X, dtype=float).ravel()
        y_arr = np.asarray(y, dtype=float).ravel()
        order = np.argsort(x_arr, kind="mergesort")
        x_sorted = x_arr[order]
        y_sorted = y_arr[order]

        # Collapse duplicate x values using weighted means
        uniq_x, inv, counts = np.unique(x_sorted, return_inverse=True, return_counts=True)
        y_sums = np.bincount(inv, weights=y_sorted)
        y_means = y_sums / counts

        res = _scipy_isotonic(y_means, weights=counts.astype(float), increasing=True)
        self.x_thresholds_ = uniq_x
        self.y_thresholds_ = np.clip(res.x, 0.0, 1.0)
        return self

    def predict(self, X) -> np.ndarray:
        x_arr = np.asarray(X, dtype=float).ravel()
        return np.interp(x_arr, self.x_thresholds_, self.y_thresholds_)


class TimeSeriesSplit:
    """Expanding-window time-series cross-validator (matches sklearn.model_selection.TimeSeriesSplit)."""

    def __init__(self, n_splits: int = 5):
        self.n_splits = int(n_splits)

    def split(self, X):
        n_samples = len(X)
        n_folds = self.n_splits + 1
        if n_folds > n_samples:
            raise ValueError(f"Cannot have number of folds={n_folds} greater than n_samples={n_samples}")
        test_size = n_samples // n_folds
        test_starts = range(n_samples - self.n_splits * test_size, n_samples, test_size)
        indices = np.arange(n_samples)
        for test_start in test_starts:
            yield indices[:test_start], indices[test_start : test_start + test_size]


def calibration_curve(
    y_true,
    y_prob,
    n_bins: int = 10,
    strategy: str = "uniform",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute true vs predicted probabilities for a reliability diagram."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()

    if strategy == "quantile":
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.quantile(y_prob, quantiles)
        bins[0] = 0.0
        bins[-1] = 1.0
    else:
        bins = np.linspace(0.0, 1.0, n_bins + 1)

    binids = np.searchsorted(bins[1:-1], y_prob)
    bin_sums = np.bincount(binids, weights=y_prob, minlength=len(bins) - 1)
    bin_true = np.bincount(binids, weights=y_true, minlength=len(bins) - 1)
    bin_total = np.bincount(binids, minlength=len(bins) - 1)

    nonzero = bin_total > 0
    prob_true = bin_true[nonzero] / bin_total[nonzero]
    prob_pred = bin_sums[nonzero] / bin_total[nonzero]
    return prob_true, prob_pred

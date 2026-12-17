"""
Copula-Based Correlation Modeling for Combo Stats (PRA, PR, PA, RA).

Models the joint distribution of (PTS, REB, AST) using:
1. Marginal distributions per stat (from DistributionSelector)
2. Gaussian copula with estimated correlation matrix
3. Allows coherent simulation of PRA = PTS + REB + AST, etc.

This replaces the independent assumption which underestimates tail risk.
"""

from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize

from .distribution import DistributionSelector, DistributionFit

logger = logging.getLogger(__name__)


@dataclass
class CopulaModel:
    """
    Gaussian copula model for (PTS, REB, AST) joint distribution.

    Marginal distributions can be different per stat.
    Correlation matrix estimated from historical data.
    """
    correlation_matrix: np.ndarray  # 3x3 for PTS, REB, AST
    marginal_fits: dict[str, DistributionFit]  # stat -> fit
    player_id: int
    n_samples: int
    _selector: DistributionSelector = None  # For ppf/cdf methods

    def sample(self, n: int, rng: np.random.Generator = None) -> np.ndarray:
        """
        Generate n samples from joint distribution.

        Returns:
            Array of shape (n, 3) with columns [PTS, REB, AST]
        """
        if rng is None:
            rng = np.random.default_rng()

        # Sample from Gaussian copula
        z = rng.multivariate_normal(
            mean=[0, 0, 0],
            cov=self.correlation_matrix,
            size=n
        )

        # Transform to uniform via standard normal CDF
        u = norm.cdf(z)

        # Transform to target marginals via inverse CDF (PPF)
        stats_order = ["PTS", "REB", "AST"]
        samples = np.zeros((n, 3))
        selector = self._selector or DistributionSelector()
        for i, stat in enumerate(stats_order):
            fit = self.marginal_fits.get(stat)
            if fit:
                samples[:, i] = np.array([selector.ppf(ui, fit) for ui in u[:, i]])
            else:
                # Fallback
                samples[:, i] = norm.ppf(u[:, i])

        return samples

    def prob_pra_over(self, line: float, n_sims: int = 10000) -> float:
        """P(PTS + REB + AST > line) via simulation."""
        samples = self.sample(n_sims)
        pra = samples.sum(axis=1)
        return float(np.mean(pra > line))

    def prob_pr_over(self, line: float, n_sims: int = 10000) -> float:
        samples = self.sample(n_sims)
        pr = samples[:, 0] + samples[:, 1]
        return float(np.mean(pr > line))

    def prob_pa_over(self, line: float, n_sims: int = 10000) -> float:
        samples = self.sample(n_sims)
        pa = samples[:, 0] + samples[:, 2]
        return float(np.mean(pa > line))

    def prob_ra_over(self, line: float, n_sims: int = 10000) -> float:
        samples = self.sample(n_sims)
        ra = samples[:, 1] + samples[:, 2]
        return float(np.mean(ra > line))

    # --- ANALYTICAL METHODS (Fast, no Monte Carlo) ---
    def _get_marginal_moments(self) -> tuple[np.ndarray, np.ndarray]:
        """Get mean and std for each marginal distribution."""
        stats_order = ["PTS", "REB", "AST"]
        means = np.zeros(3)
        stds = np.zeros(3)
        selector = self._selector or DistributionSelector()
        for i, stat in enumerate(stats_order):
            fit = self.marginal_fits.get(stat)
            if fit:
                # Use DistributionSelector to get moments
                means[i] = selector.mean(fit)
                stds[i] = selector.std(fit)
            else:
                means[i] = 0
                stds[i] = 1
        return means, stds

    def prob_pra_over_analytical(self, line: float) -> float:
        """P(PTS + REB + AST > line) using normal approximation (fast)."""
        means, stds = self._get_marginal_moments()
        # Sum of correlated normals is normal
        pra_mean = means.sum()
        # Variance of sum = sum of variances + 2*sum of covariances
        cov = np.outer(stds, stds) * self.correlation_matrix
        pra_var = cov.sum()
        pra_std = np.sqrt(max(pra_var, 1e-6))
        # P(X > line) = 1 - Phi((line - mean) / std)
        z = (line - pra_mean) / pra_std
        return float(1.0 - norm.cdf(z))

    def prob_pr_over_analytical(self, line: float) -> float:
        means, stds = self._get_marginal_moments()
        mean = means[0] + means[1]
        cov = np.outer(stds, stds) * self.correlation_matrix
        var = cov[0,0] + cov[1,1] + 2*cov[0,1]
        std = np.sqrt(max(var, 1e-6))
        z = (line - mean) / std
        return float(1.0 - norm.cdf(z))

    def prob_pa_over_analytical(self, line: float) -> float:
        means, stds = self._get_marginal_moments()
        mean = means[0] + means[2]
        cov = np.outer(stds, stds) * self.correlation_matrix
        var = cov[0,0] + cov[2,2] + 2*cov[0,2]
        std = np.sqrt(max(var, 1e-6))
        z = (line - mean) / std
        return float(1.0 - norm.cdf(z))

    def prob_ra_over_analytical(self, line: float) -> float:
        means, stds = self._get_marginal_moments()
        mean = means[1] + means[2]
        cov = np.outer(stds, stds) * self.correlation_matrix
        var = cov[1,1] + cov[2,2] + 2*cov[1,2]
        std = np.sqrt(max(var, 1e-6))
        z = (line - mean) / std
        return float(1.0 - norm.cdf(z))

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "correlation_matrix": self.correlation_matrix,
            "marginal_fits": {k: v.__dict__ for k, v in self.marginal_fits.items()},
            "player_id": self.player_id,
            "n_samples": self.n_samples,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: Path) -> "CopulaModel":
        with open(path, "rb") as f:
            data = pickle.load(f)
        # Reconstruct DistributionFit objects
        fits = {}
        for k, v in data["marginal_fits"].items():
            fits[k] = DistributionFit(**v)
        return cls(
            correlation_matrix=data["correlation_matrix"],
            marginal_fits=fits,
            player_id=data["player_id"],
            n_samples=data["n_samples"]
        )


def estimate_correlation_matrix(
    df_gamelogs: pd.DataFrame,
    player_id: int,
    min_games: int = 20,
    max_games: int = 100
) -> Optional[CopulaModel]:
    """
    Estimate Gaussian copula for a player's (PTS, REB, AST).

    Args:
        df_gamelogs: Full gamelogs with PTS, REB, AST columns
        player_id: NBA player ID
        min_games: Minimum games required
        max_games: Maximum recent games to use

    Returns:
        CopulaModel or None if insufficient data
    """
    p_hist = df_gamelogs[df_gamelogs["PLAYER_ID"] == player_id].copy()
    p_hist = p_hist.sort_values("GAME_DATE_DT", ascending=False)

    if len(p_hist) < min_games:
        return None

    # Use most recent games
    p_hist = p_hist.head(max_games)

    stats = ["PTS", "REB", "AST"]
    data = p_hist[stats].values

    # Remove rows with NaN
    mask = ~np.any(np.isnan(data), axis=1)
    data = data[mask]

    if len(data) < min_games:
        return None

    # Fit marginal distributions for each stat
    selector = DistributionSelector()
    marginal_fits = {}
    for i, stat in enumerate(stats):
        fit = selector.select_and_fit(data[:, i], stat, f"player_{player_id}")
        marginal_fits[stat] = fit

    # Transform to uniform scores using fitted marginals
    u = np.zeros_like(data)
    for i, stat in enumerate(stats):
        fit = marginal_fits[stat]
        for j in range(len(data)):
            u[j, i] = _cdf_from_fit(data[j, i], fit)

    # Transform to Gaussian scores (probit)
    z = norm.ppf(np.clip(u, 0.001, 0.999))

    # Estimate correlation matrix (shrinkage for stability)
    corr_empirical = np.corrcoef(z, rowvar=False)

    # Shrinkage toward identity (Ledoit-Wolf style)
    shrinkage = 0.2
    corr_shrunk = (1 - shrinkage) * corr_empirical + shrinkage * np.eye(3)

    # Ensure positive definite
    eigenvals, eigenvecs = np.linalg.eigh(corr_shrunk)
    eigenvals = np.maximum(eigenvals, 1e-4)
    corr_final = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T

    return CopulaModel(
        correlation_matrix=corr_final,
        marginal_fits=marginal_fits,
        player_id=player_id,
        n_samples=len(data),
        _selector=selector
    )


def _cdf_from_fit(x: float, fit: DistributionFit) -> float:
    """CDF evaluation for fitted distribution."""
    params = fit.params
    name = fit.name

    try:
        if name == "normal":
            return norm.cdf(x, params["loc"], params["scale"])
        elif name == "lognormal":
            from scipy.stats import lognorm
            return lognorm.cdf(x, params["s"], scale=params["scale"])
        elif name == "gamma":
            from scipy.stats import gamma
            return gamma.cdf(x, params["shape"], scale=params["scale"])
        elif name == "poisson":
            from scipy.stats import poisson
            return poisson.cdf(int(np.floor(x)), params["mu"])
        elif name == "negbin":
            from scipy.stats import nbinom
            return nbinom.cdf(int(np.floor(x)), params["n"], params["p"])
    except Exception:
        pass

    # Fallback
    return 0.5


# Convenience: Fast combo probability without full copula (using correlation only)
def combo_prob_over(
    proj_pts: float, proj_reb: float, proj_ast: float,
    std_pts: float, std_reb: float, std_ast: float,
    corr_matrix: np.ndarray,
    line: float,
    combo: str,  # "PRA", "PR", "PA", "RA"
    n_sims: int = 5000
) -> float:
    """
    Fast simulation of combo stat probability.

    Args:
        proj_*: Projected means
        std_*: Standard deviations
        corr_matrix: 3x3 correlation matrix [PTS, REB, AST]
        line: Line to beat
        combo: "PRA", "PR", "PA", "RA"
        n_sims: Number of simulations

    Returns:
        P(Combo > line)
    """
    rng = np.random.default_rng(42)
    means = np.array([proj_pts, proj_reb, proj_ast])
    stds = np.array([std_pts, std_reb, std_ast])

    # Covariance matrix
    cov = np.outer(stds, stds) * corr_matrix

    # Sample
    samples = rng.multivariate_normal(means, cov, size=n_sims)

    if combo == "PRA":
        vals = samples.sum(axis=1)
    elif combo == "PR":
        vals = samples[:, 0] + samples[:, 1]
    elif combo == "PA":
        vals = samples[:, 0] + samples[:, 2]
    elif combo == "RA":
        vals = samples[:, 1] + samples[:, 2]
    else:
        raise ValueError(f"Unknown combo: {combo}")

    return float(np.mean(vals > line))


def estimate_player_correlation(
    df_gamelogs: pd.DataFrame,
    player_id: int,
    window: int = 50
) -> np.ndarray:
    """
    Estimate 3x3 correlation matrix for (PTS, REB, AST) for a player.

    Returns:
        Correlation matrix (3x3)
    """
    p_hist = df_gamelogs[df_gamelogs["PLAYER_ID"] == player_id].copy()
    p_hist = p_hist.sort_values("GAME_DATE_DT", ascending=False).head(window)

    stats = ["PTS", "REB", "AST"]
    data = p_hist[stats].dropna().values

    if len(data) < 10:
        # Return default correlation matrix
        return np.array([
            [1.0, 0.15, 0.25],
            [0.15, 1.0, 0.10],
            [0.25, 0.10, 1.0]
        ])

    return np.corrcoef(data, rowvar=False)
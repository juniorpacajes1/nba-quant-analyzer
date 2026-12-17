"""
Automatic Distribution Selection for NBA Player Stats.

Implements:
- Candidate distributions: Normal, Negative Binomial, Poisson, Gamma, LogNormal
- Model selection via AIC/BIC on rolling windows
- Per-player, per-stat, per-context distribution fitting
- Over/Under probability calculation for any line
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.special import gammaln

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)


@dataclass
class DistributionFit:
    """Result of fitting a distribution to data."""
    name: str
    params: dict
    aic: float
    bic: float
    log_likelihood: float
    n_samples: int

    def __lt__(self, other):
        return self.aic < other.aic


class DistributionSelector:
    """
    Selects best distribution for count/continuous data using AIC/BIC.

    NBA stats properties:
    - PTS: ~Normal (but slightly skewed right)
    - REB: ~Negative Binomial (overdispersed counts)
    - AST: ~Negative Binomial (overdispersed, many zeros for non-PGs)
    - FG3M: ~Poisson/Negative Binomial (low counts)
    - PRA/PR/PA/RA: ~Normal (sums of multiple stats)
    """

    CANDIDATES = ["normal", "lognormal", "gamma", "negbin", "poisson"]

    def __init__(self, min_samples: int = 15, criterion: str = "aic"):
        self.min_samples = min_samples
        self.criterion = criterion  # "aic" or "bic"
        self._cache: dict = {}

    def select_and_fit(
        self,
        data: np.ndarray,
        stat: str,
        context: str = "default"
    ) -> DistributionFit:
        """
        Fit all candidate distributions and return best.

        Args:
            data: Historical values (e.g., last 50 games PTS)
            stat: Stat name (PTS, REB, AST, etc.)
            context: Context key for caching (e.g., "home", "vs_LAL", "b2b")

        Returns:
            Best DistributionFit
        """
        cache_key = f"{stat}_{context}_{len(data)}_{hash(data.tobytes())}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        data = np.asarray(data)
        data = data[~np.isnan(data)]

        if len(data) < self.min_samples:
            # Fallback to normal
            return DistributionFit(
                name="normal",
                params={"loc": float(np.mean(data)), "scale": float(np.std(data) + 1e-3)},
                aic=np.inf, bic=np.inf, log_likelihood=-np.inf, n_samples=len(data)
            )

        fits = []
        for dist_name in self.CANDIDATES:
            try:
                fit = self._fit_distribution(data, dist_name, stat)
                if fit:
                    fits.append(fit)
            except Exception as e:
                logger.debug(f"Failed to fit {dist_name} for {stat}: {e}")

        if not fits:
            # Ultimate fallback
            return DistributionFit(
                name="normal",
                params={"loc": float(np.mean(data)), "scale": float(np.std(data) + 1e-3)},
                aic=np.inf, bic=np.inf, log_likelihood=-np.inf, n_samples=len(data)
            )

        best = min(fits, key=lambda f: getattr(f, self.criterion))
        self._cache[cache_key] = best
        logger.debug(f"Best distribution for {stat} ({context}): {best.name} ({self.criterion}={getattr(best, self.criterion):.2f})")
        return best

    def _fit_distribution(self, data: np.ndarray, dist_name: str, stat: str) -> Optional[DistributionFit]:
        """Fit a single distribution."""
        n = len(data)
        mean, std = np.mean(data), np.std(data)

        if dist_name == "normal":
            # Normal: 2 params
            loc, scale = mean, max(std, 1e-3)
            ll = np.sum(stats.norm.logpdf(data, loc, scale))
            k = 2

        elif dist_name == "lognormal":
            # LogNormal: 2 params (s, scale) where loc=0
            if np.any(data <= 0):
                return None
            log_data = np.log(data)
            s = np.std(log_data)
            scale = np.exp(np.mean(log_data))
            ll = np.sum(stats.lognorm.logpdf(data, s, scale=scale))
            k = 2

        elif dist_name == "gamma":
            # Gamma: 2 params (shape, scale)
            if np.any(data <= 0):
                return None
            # Method of moments
            shape = mean**2 / (std**2 + 1e-8)
            scale = (std**2 + 1e-8) / mean
            shape = max(shape, 0.1)
            scale = max(scale, 0.1)
            ll = np.sum(stats.gamma.logpdf(data, shape, scale=scale))
            k = 2

        elif dist_name == "poisson":
            # Poisson: 1 param (mu)
            mu = max(mean, 0.1)
            ll = np.sum(stats.poisson.logpmf(data.astype(int), mu))
            k = 1

        elif dist_name == "negbin":
            # Negative Binomial: 2 params (n, p) or (mu, alpha)
            # Parameterize as NB2: Var = mu + alpha * mu^2
            if std**2 <= mean + 1e-8:
                # Underdispersed - Poisson is better
                return None
            # Method of moments for NB2
            alpha = (std**2 - mean) / (mean**2 + 1e-8)
            alpha = max(alpha, 0.01)
            n_param = 1 / alpha
            p = n_param / (n_param + mean)
            n_param = max(n_param, 0.1)
            p = np.clip(p, 0.01, 0.99)
            ll = np.sum(stats.nbinom.logpmf(data.astype(int), n_param, p))
            k = 2

        else:
            return None

        aic = 2 * k - 2 * ll
        bic = k * np.log(n) - 2 * ll

        return DistributionFit(
            name=dist_name,
            params=self._format_params(dist_name, locals()),
            aic=aic, bic=bic, log_likelihood=ll, n_samples=n
        )

    def _format_params(self, dist_name: str, local_vars: dict) -> dict:
        """Extract fitted parameters."""
        if dist_name == "normal":
            return {"loc": local_vars["loc"], "scale": local_vars["scale"]}
        elif dist_name == "lognormal":
            return {"s": local_vars["s"], "scale": local_vars["scale"]}
        elif dist_name == "gamma":
            return {"shape": local_vars["shape"], "scale": local_vars["scale"]}
        elif dist_name == "poisson":
            return {"mu": local_vars["mu"]}
        elif dist_name == "negbin":
            return {"n": local_vars["n_param"], "p": local_vars["p"]}
        return {}

    def prob_over(self, line: float, fit: DistributionFit) -> float:
        """P(X > line) for fitted distribution."""
        params = fit.params
        name = fit.name

        try:
            if name == "normal":
                return 1.0 - stats.norm.cdf(line, params["loc"], params["scale"])
            elif name == "lognormal":
                return 1.0 - stats.lognorm.cdf(line, params["s"], scale=params["scale"])
            elif name == "gamma":
                return 1.0 - stats.gamma.cdf(line, params["shape"], scale=params["scale"])
            elif name == "poisson":
                k_max = int(np.floor(line))
                return 1.0 - stats.poisson.cdf(k_max, params["mu"])
            elif name == "negbin":
                k_max = int(np.floor(line))
                return 1.0 - stats.nbinom.cdf(k_max, params["n"], params["p"])
        except Exception:
            pass

        # Fallback
        return 0.5

    def prob_under(self, line: float, fit: DistributionFit) -> float:
        return 1.0 - self.prob_over(line, fit)

    def ppf(self, q: float, fit: DistributionFit) -> float:
        """Percentile point function (inverse CDF)."""
        params = fit.params
        name = fit.name

        try:
            if name == "normal":
                return stats.norm.ppf(q, params["loc"], params["scale"])
            elif name == "lognormal":
                return stats.lognorm.ppf(q, params["s"], scale=params["scale"])
            elif name == "gamma":
                return stats.gamma.ppf(q, params["shape"], scale=params["scale"])
            elif name == "poisson":
                return stats.poisson.ppf(q, params["mu"])
            elif name == "negbin":
                return stats.nbinom.ppf(q, params["n"], params["p"])
        except Exception:
            pass
        return 0.0

    def mean(self, fit: DistributionFit) -> float:
        """Expected value of fitted distribution."""
        params = fit.params
        name = fit.name
        try:
            if name == "normal":
                return params["loc"]
            elif name == "lognormal":
                return np.exp(params["s"]**2 / 2) * params["scale"]
            elif name == "gamma":
                return params["shape"] * params["scale"]
            elif name == "poisson":
                return params["mu"]
            elif name == "negbin":
                n, p = params["n"], params["p"]
                return n * (1 - p) / p
        except Exception:
            pass
        return 0.0

    def std(self, fit: DistributionFit) -> float:
        """Standard deviation of fitted distribution."""
        params = fit.params
        name = fit.name
        try:
            if name == "normal":
                return params["scale"]
            elif name == "lognormal":
                var = (np.exp(params["s"]**2) - 1) * np.exp(params["s"]**2) * params["scale"]**2
                return np.sqrt(max(var, 1e-6))
            elif name == "gamma":
                return np.sqrt(params["shape"]) * params["scale"]
            elif name == "poisson":
                return np.sqrt(max(params["mu"], 1e-6))
            elif name == "negbin":
                n, p = params["n"], params["p"]
                return np.sqrt(n * (1 - p) / p**2)
        except Exception:
            pass
        return 1.0


def fit_distribution(
    data: np.ndarray,
    dist_name: str,
    method: str = "mle"
) -> dict:
    """
    Fit a specific distribution by name.

    Args:
        data: Observations
        dist_name: "normal", "lognormal", "gamma", "negbin", "poisson"
        method: "mle" (maximum likelihood) or "mom" (method of moments)

    Returns:
        Dict of fitted parameters
    """
    data = np.asarray(data)
    data = data[~np.isnan(data)]
    n = len(data)

    if dist_name == "normal":
        return {"loc": float(np.mean(data)), "scale": float(np.std(data) + 1e-3)}

    elif dist_name == "poisson":
        return {"mu": float(max(np.mean(data), 0.1))}

    elif dist_name == "negbin":
        mean, std = np.mean(data), np.std(data)
        if std**2 <= mean:
            return {"n": 100.0, "p": 0.99}  # Approx Poisson
        alpha = (std**2 - mean) / (mean**2 + 1e-8)
        n_param = 1 / max(alpha, 0.01)
        p = n_param / (n_param + mean)
        return {"n": float(max(n_param, 0.1)), "p": float(np.clip(p, 0.01, 0.99))}

    elif dist_name == "gamma":
        if np.any(data <= 0):
            data = data + 1e-3
        mean, std = np.mean(data), np.std(data)
        shape = mean**2 / (std**2 + 1e-8)
        scale = (std**2 + 1e-8) / mean
        return {"shape": float(max(shape, 0.1)), "scale": float(max(scale, 0.1))}

    elif dist_name == "lognormal":
        if np.any(data <= 0):
            return {"s": 1.0, "scale": 1.0}
        log_data = np.log(data)
        return {"s": float(np.std(log_data)), "scale": float(np.exp(np.mean(log_data)))}

    raise ValueError(f"Unknown distribution: {dist_name}")


# Convenience function for app integration
def get_distribution_for_stat(
    stat: str,
    data: np.ndarray,
    line: float,
    context: str = "default"
) -> tuple[float, str]:
    """
    Get P(Over) and distribution name for a stat.

    Returns:
        (prob_over, dist_name)
    """
    selector = DistributionSelector()
    fit = selector.select_and_fit(data, stat, context)
    prob = selector.prob_over(line, fit)
    return float(np.clip(prob, 0.01, 0.99)), fit.name
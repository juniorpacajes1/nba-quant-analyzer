"""
NBA API Client with Retry, Rate Limiting, and Caching.

Wraps nba_api with:
- Exponential backoff retry
- Rate limiting (respects NBA API limits)
- Response validation
- Structured logging
- Circuit breaker for repeated failures
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import wraps
from pathlib import Path
from typing import Callable, Optional, TypeVar

import pandas as pd
from nba_api.stats.endpoints import (
    leaguedashteamstats, leaguegamelog, playergamelog
)
from nba_api.stats.static import players, teams
from nba_api.live.nba.endpoints import scoreboard

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class APIConfig:
    """Configuration for API client."""
    max_retries: int = 3
    base_delay: float = 1.0  # seconds
    max_delay: float = 30.0
    timeout: int = 30
    rate_limit_per_minute: int = 20
    cache_dir: Path = Path("data/cache/nba")
    enable_cache: bool = True


class CircuitBreaker:
    """Simple circuit breaker for API failures."""

    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.failures = 0
        self.last_failure_time = 0
        self.state = "closed"  # closed, open, half-open

    def call(self, func: Callable, *args, **kwargs):
        if self.state == "open":
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = "half-open"
                logger.info("Circuit breaker: half-open, attempting request")
            else:
                raise RuntimeError("Circuit breaker open - too many failures")

        try:
            result = func(*args, **kwargs)
            self.on_success()
            return result
        except Exception as e:
            self.on_failure()
            raise

    def on_success(self):
        self.failures = 0
        self.state = "closed"

    def on_failure(self):
        self.failures += 1
        self.last_failure_time = time.time()
        if self.failures >= self.failure_threshold:
            self.state = "open"
            logger.warning(f"Circuit breaker opened after {self.failures} failures")


def retry_with_backoff(config: APIConfig):
    """Decorator for retry with exponential backoff."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            last_exception = None
            for attempt in range(config.max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < config.max_retries:
                        delay = min(config.base_delay * (2 ** attempt), config.max_delay)
                        logger.warning(f"{func.__name__} failed (attempt {attempt+1}/{config.max_retries}): {e}. Retrying in {delay:.1f}s...")
                        time.sleep(delay)
                    else:
                        logger.error(f"{func.__name__} failed after {config.max_retries} retries: {e}")
            raise last_exception
        return wrapper
    return decorator


class RateLimiter:
    """Token bucket rate limiter."""

    def __init__(self, rate_per_minute: int):
        self.rate = rate_per_minute / 60.0  # per second
        self.tokens = rate_per_minute
        self.last_update = time.time()

    def acquire(self):
        now = time.time()
        # Refill tokens
        self.tokens = min(
            self.rate * 60,
            self.tokens + (now - self.last_update) * self.rate
        )
        self.last_update = now

        if self.tokens < 1:
            wait_time = (1 - self.tokens) / self.rate
            logger.debug(f"Rate limit: waiting {wait_time:.2f}s")
            time.sleep(wait_time)
            self.tokens = 0
        else:
            self.tokens -= 1


class NBAClient:
    """
    Robust NBA API client.

    Usage:
        client = NBAClient()
        df = client.get_league_gamelog("2024-25")
        df_teams = client.get_team_metrics("2024-25")
    """

    def __init__(self, config: APIConfig = None):
        self.config = config or APIConfig()
        self.rate_limiter = RateLimiter(self.config.rate_limit_per_minute)
        self.circuit_breaker = CircuitBreaker()
        self._cache = {}
        self._static_cache = {}

        if self.config.enable_cache:
            self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cached_call(self, cache_key: str, func: Callable, *args, **kwargs):
        """Execute with disk cache."""
        if not self.config.enable_cache:
            return func(*args, **kwargs)

        cache_file = self.config.cache_dir / f"{cache_key}.parquet"

        # Check memory cache first
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Check disk cache
        if cache_file.exists():
            try:
                df = pd.read_parquet(cache_file)
                self._cache[cache_key] = df
                return df
            except Exception as e:
                logger.warning(f"Cache read failed for {cache_key}: {e}")

        # Execute
        result = func(*args, **kwargs)

        # Cache result
        if isinstance(result, pd.DataFrame) and not result.empty:
            try:
                result.to_parquet(cache_file)
                self._cache[cache_key] = result
            except Exception as e:
                logger.warning(f"Cache write failed for {cache_key}: {e}")

        return result

    def _execute(self, func: Callable, *args, **kwargs):
        """Execute with rate limiting and circuit breaker."""
        self.rate_limiter.acquire()
        return self.circuit_breaker.call(func, *args, **kwargs)

    @retry_with_backoff(APIConfig())
    def get_active_players(self) -> dict[str, int]:
        """Get active players {name: id}."""
        cache_key = "active_players"
        if cache_key in self._static_cache:
            return self._static_cache[cache_key]

        def _fetch():
            active = players.get_active_players()
            return {p["full_name"]: p["id"] for p in active}

        result = self._cached_call(cache_key, _fetch)
        self._static_cache[cache_key] = result
        return result

    @retry_with_backoff(APIConfig())
    def get_teams(self) -> tuple[dict, dict]:
        """Get team mappings (abbr->full, full->abbr)."""
        cache_key = "teams"
        if cache_key in self._static_cache:
            return self._static_cache[cache_key]

        def _fetch():
            t_list = teams.get_teams()
            abbr_to_full = {t["abbreviation"]: t["full_name"] for t in t_list}
            full_to_abbr = {t["full_name"]: t["abbreviation"] for t in t_list}
            return abbr_to_full, full_to_abbr

        result = self._cached_call(cache_key, _fetch)
        self._static_cache[cache_key] = result
        return result

    @retry_with_backoff(APIConfig())
    def get_league_team_stats(
        self,
        season: str,
        measure_type: str = "Advanced",
        per_mode: str = "PerGame"
    ) -> pd.DataFrame:
        """Get league-wide team stats."""
        cache_key = f"team_stats_{season}_{measure_type}_{per_mode}"

        def _fetch():
            endpoint = leaguedashteamstats.LeagueDashTeamStats(
                season=season,
                measure_type_detailed_defense=measure_type,
                per_mode_detailed=per_mode,
                timeout=self.config.timeout
            )
            return endpoint.get_data_frames()[0]

        return self._cached_call(cache_key, lambda: self._execute(_fetch))

    @retry_with_backoff(APIConfig())
    def get_league_gamelog(
        self,
        season: str,
        player_or_team: str = "P"
    ) -> pd.DataFrame:
        """Get league gamelog (all players or teams)."""
        cache_key = f"gamelog_{season}_{player_or_team}"

        def _fetch():
            endpoint = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation=player_or_team,
                timeout=self.config.timeout
            )
            return endpoint.get_data_frames()[0]

        return self._cached_call(cache_key, lambda: self._execute(_fetch))

    @retry_with_backoff(APIConfig())
    def get_player_gamelog(self, player_id: int, season: str) -> pd.DataFrame:
        """Get single player gamelog."""
        cache_key = f"player_gamelog_{player_id}_{season}"

        def _fetch():
            endpoint = playergamelog.PlayerGameLog(
                player_id=player_id,
                season=season,
                timeout=self.config.timeout
            )
            return endpoint.get_data_frames()[0]

        return self._cached_call(cache_key, lambda: self._execute(_fetch))

    @retry_with_backoff(APIConfig())
    def get_today_scoreboard(self) -> list:
        """Get today's games from live scoreboard."""
        cache_key = f"scoreboard_{datetime.now().strftime('%Y%m%d')}"

        def _fetch():
            board = scoreboard.ScoreBoard()
            return board.games.get_dict()

        # Scoreboard changes frequently - short cache or no cache
        return self._execute(_fetch)

    def get_team_metrics(self, season: str) -> pd.DataFrame:
        """
        Get comprehensive team metrics (advanced + opponent).

        Returns DataFrame with: TEAM_ID, TEAM_NAME, GP, W, L,
        OFF_RATING, DEF_RATING, NET_RATING, PACE,
        OPP_PTS, OPP_REB, OPP_AST, OPP_FG3M,
        OPP_PRA, OPP_PR, OPP_PA, OPP_RA
        """
        # Advanced stats
        adv = self.get_league_team_stats(season, "Advanced", "PerGame")[
            ["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]
        ]

        # Opponent stats
        opp = self.get_league_team_stats(season, "Opponent", "PerGame")[
            ["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]
        ]

        df = adv.merge(opp, on="TEAM_ID")
        df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
        df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
        df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
        df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]

        return df

    def get_all_gamelogs_enriched(self, season: str) -> pd.DataFrame:
        """
        Get all player gamelogs with enriched features.

        Adds: MIN_NUM, GAME_DATE_DT, PRA, PR, PA, RA, LOC, OPP_ABBR
        """
        df = self.get_league_gamelog(season, "P")

        if df.empty:
            return df

        # Parse minutes
        df["MIN_NUM"] = df["MIN"].apply(self._parse_minutes)

        # Parse date
        df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")

        # Combo stats
        df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
        df["PR"] = df["PTS"] + df["REB"]
        df["PA"] = df["PTS"] + df["AST"]
        df["RA"] = df["REB"] + df["AST"]

        # Location
        df["LOC"] = df["MATCHUP"].apply(lambda x: "Local" if "vs." in str(x) else "Visitante")

        # Opponent abbreviation
        df["OPP_ABBR"] = df["MATCHUP"].apply(lambda x: str(x).split()[-1])

        # Sort
        df = df.sort_values("GAME_DATE_DT", ascending=False).reset_index(drop=True)

        return df

    @staticmethod
    def _parse_minutes(val) -> float:
        if pd.isna(val):
            return 0.0
        if isinstance(val, (int, float)):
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

    def clear_cache(self):
        """Clear memory cache."""
        self._cache.clear()
        logger.info("NBA client memory cache cleared")


# Convenience function for backward compatibility
def get_nba_client(config: APIConfig = None) -> NBAClient:
    return NBAClient(config)
"""
NBA Quant Analyzer - Data Pipeline.

Robust data fetching with:
- Retry logic, rate limiting, circuit breakers
- Schema validation (pydantic)
- Unified interface for NBA API, Odds APIs, Injuries
- Incremental updates, caching, monitoring
"""

from .nba_client import NBAClient, APIConfig
from .odds_client import BaseOddsClient, PropLineClient, SportsGameOddsClient, TheOddsAPIClient, create_odds_client
from .injuries_client import InjuriesClient
from .pipeline import DataPipeline

__all__ = [
    "NBAClient",
    "APIConfig",
    "BaseOddsClient",
    "PropLineClient",
    "SportsGameOddsClient",
    "TheOddsAPIClient",
    "create_odds_client",
    "InjuriesClient",
    "DataPipeline",
]
"""
NBA Injuries Client.

Fetches and parses injury data from multiple sources:
- ESPN (free, public JSON)
- Rotowire (if API key available)
- Merges and enriches with severity, probability of playing
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import requests
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class InjuryRecord:
    """Standardized injury record."""
    player_name: str
    team: str
    status: str  # Out, Doubtful, Questionable, Probable, Available
    detail: str
    severity: Optional[str] = None  # Minor, Moderate, Severe, Season-ending
    expected_return: Optional[str] = None  # Date or "TBD"
    practice_status: Optional[str] = None  # DNP, Limited, Full
    probability_play: float = 0.5  # 0-1 estimated probability of playing
    source: str = "ESPN"
    updated_at: datetime = field(default_factory=datetime.now)


@dataclass
class InjuriesConfig:
    cache_dir: Path = Path("data/cache/injuries")
    cache_ttl_minutes: int = 15
    espn_url: str = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    rotowire_url: Optional[str] = None
    rotowire_key: Optional[str] = None
    enable_cache: bool = True


class InjuriesClient:
    """
    Fetches and merges injury reports from multiple sources.

    Provides:
    - Unified injury DataFrame
    - Player lookup (normalized names)
    - Team lookup
    - Probability of playing estimates
    """

    def __init__(self, config: InjuriesConfig = None):
        self.config = config or InjuriesConfig()
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "NBA-Quant-Analyzer/1.0"})
        self._cache: Optional[dict] = None
        self._cache_time: Optional[datetime] = None

        if self.config.enable_cache:
            self.config.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(self, force_refresh: bool = False) -> dict:
        """
        Fetch injuries from all sources and merge.

        Returns:
            Dict with: injuries_df, player_map, team_map
        """
        # Check cache
        if not force_refresh and self._is_cache_valid():
            logger.info("Using cached injury data")
            return self._cache

        # Fetch from sources
        espn_data = self._fetch_espn()
        rotowire_data = self._fetch_rotowire() if self.config.rotowire_url else []

        # Merge (ESPN is primary, Rotowire enriches)
        merged = self._merge_sources(espn_data, rotowire_data)

        # Build lookup maps
        player_map, team_map = self._build_maps(merged)

        result = {
            "injuries_df": merged,
            "player_map": player_map,
            "team_map": team_map,
            "fetched_at": datetime.now()
        }

        # Cache
        self._cache = result
        self._cache_time = datetime.now()
        self._save_cache(result)

        return result

    def _is_cache_valid(self) -> bool:
        if self._cache is None or self._cache_time is None:
            return False
        age = datetime.now() - self._cache_time
        return age < timedelta(minutes=self.config.cache_ttl_minutes)

    def _save_cache(self, data: dict):
        if not self.config.enable_cache:
            return
        try:
            cache_file = self.config.cache_dir / "injuries.json"
            payload = {
                "fetched_at": data["fetched_at"].isoformat(),
                "injuries": data["injuries_df"].to_dict(orient="records")
            }
            with open(cache_file, "w") as f:
                import json
                json.dump(payload, f, default=str, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Injury cache save failed: {e}")

    def _load_cache(self) -> Optional[dict]:
        if not self.config.enable_cache:
            return None
        try:
            cache_file = self.config.cache_dir / "injuries.json"
            if not cache_file.exists():
                return None
            with open(cache_file) as f:
                import json
                data = json.load(f)
            data["fetched_at"] = datetime.fromisoformat(data["fetched_at"])
            data["injuries_df"] = pd.DataFrame(data["injuries"])
            return data
        except Exception as e:
            logger.warning(f"Injury cache load failed: {e}")
            return None

    def _fetch_espn(self) -> list[InjuryRecord]:
        """Fetch from ESPN public API."""
        try:
            resp = self.session.get(self.config.espn_url, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error(f"ESPN injuries fetch failed: {e}")
            return []

        records = []
        for team_block in data.get("injuries", []):
            team_name = team_block.get("displayName", "Unknown")
            team_abbr = team_name.split()[-1].upper()

            for inj in team_block.get("injuries", []):
                athlete = inj.get("athlete", {})
                p_name = athlete.get("displayName", "Unknown")
                status = inj.get("status", "Unknown")
                detail = inj.get("shortComment") or inj.get("details", {}).get("type", "") or ""

                # Estimate probability of playing from status
                prob = self._status_to_probability(status)

                records.append(InjuryRecord(
                    player_name=p_name,
                    team=team_name,
                    status=status,
                    detail=detail[:200],
                    probability_play=prob,
                    source="ESPN"
                ))

        return records

    def _fetch_rotowire(self) -> list[InjuryRecord]:
        """Fetch from Rotowire (if configured)."""
        if not self.config.rotowire_url or not self.config.rotowire_key:
            return []

        try:
            headers = {"Authorization": f"Bearer {self.config.rotowire_key}"}
            resp = self.session.get(self.config.rotowire_url, headers=headers, timeout=15)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.warning(f"Rotowire fetch failed: {e}")
            return []

        records = []
        # Parse Rotowire format (would need to adapt to actual API)
        for item in data.get("injuries", []):
            records.append(InjuryRecord(
                player_name=item.get("player", ""),
                team=item.get("team", ""),
                status=item.get("status", ""),
                detail=item.get("detail", ""),
                severity=item.get("severity"),
                expected_return=item.get("return_date"),
                practice_status=item.get("practice"),
                probability_play=self._status_to_probability(item.get("status", "")),
                source="Rotowire"
            ))
        return records

    def _merge_sources(self, espn: list, rotowire: list) -> pd.DataFrame:
        """Merge ESPN and Rotowire, preferring Rotowire for enriched fields."""
        # Convert to DataFrames
        espn_df = pd.DataFrame([r.__dict__ for r in espn]) if espn else pd.DataFrame()
        rw_df = pd.DataFrame([r.__dict__ for r in rotowire]) if rotowire else pd.DataFrame()

        if rw_df.empty:
            return espn_df

        # Merge on player+team
        if not espn_df.empty:
            merged = espn_df.merge(
                rw_df[["player_name", "team", "severity", "expected_return", "practice_status", "probability_play"]],
                on=["player_name", "team"],
                how="left",
                suffixes=("", "_rw")
            )
            # Use Rotowire probability if available
            merged["probability_play"] = merged["probability_play_rw"].fillna(merged["probability_play"])
            merged["severity"] = merged["severity"].fillna(merged.get("severity_rw"))
            merged["expected_return"] = merged["expected_return"].fillna(merged.get("expected_return_rw"))
            merged["practice_status"] = merged["practice_status"].fillna(merged.get("practice_status_rw"))
            # Drop extra columns
            drop_cols = [c for c in merged.columns if c.endswith("_rw")]
            merged = merged.drop(columns=drop_cols)
            return merged

        return rw_df

    def _build_maps(self, df: pd.DataFrame) -> tuple[dict, dict]:
        """Build player and team lookup maps."""
        player_map = {}
        team_map = {}

        for _, row in df.iterrows():
            norm_name = self._normalize_name(row["player_name"])
            player_map[norm_name] = row.to_dict()

            team_key = row["team"].split()[-1].lower()
            if team_key not in team_map:
                team_map[team_key] = []
            team_map[team_key].append(row.to_dict())

        return player_map, team_map

    @staticmethod
    def _normalize_name(name: str) -> str:
        import unicodedata, re
        if not name:
            return ""
        nfkd = unicodedata.normalize("NFKD", str(name))
        no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
        clean = re.sub(r"[^a-z0-9\s]", "", no_accents.lower())
        suffixes = {"jr", "sr", "ii", "iii", "iv", "v"}
        tokens = [t for t in clean.split() if t not in suffixes]
        return " ".join(tokens)

    @staticmethod
    def _status_to_probability(status: str) -> float:
        """Convert injury status to probability of playing."""
        status = str(status).lower()
        if "out" in status or "season" in status:
            return 0.0
        elif "doubtful" in status:
            return 0.15
        elif "questionable" in status:
            return 0.45
        elif "probable" in status:
            return 0.85
        elif "available" in status or "active" in status:
            return 0.95
        return 0.5  # Unknown

    def get_player_injury(self, player_name: str) -> Optional[InjuryRecord]:
        """Get injury info for a specific player."""
        result = self.fetch()
        norm = self._normalize_name(player_name)
        data = result["player_map"].get(norm)
        if data:
            return InjuryRecord(**data)
        return None

    def get_team_injuries(self, team_name: str) -> list[InjuryRecord]:
        """Get all injuries for a team."""
        result = self.fetch()
        team_key = team_name.split()[-1].lower()
        injuries = result["team_map"].get(team_key, [])
        return [InjuryRecord(**i) for i in injuries]

    def get_teammates_out(self, team_name: str, exclude_player: str) -> list[InjuryRecord]:
        """Get Out/Doubtful teammates excluding a player."""
        team_inj = self.get_team_injuries(team_name)
        norm_ex = self._normalize_name(exclude_player)
        return [
            inj for inj in team_inj
            if self._normalize_name(inj.player_name) != norm_ex
            and inj.status.lower() in ("out", "doubtful")
        ]


# Convenience
def get_injuries_client(config: InjuriesConfig = None) -> InjuriesClient:
    return InjuriesClient(config)
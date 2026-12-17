"""
Live Prediction Tracker & Automatic Next-Day Grader (SQLite: apuestas_nba.db).

Creates and manages a dedicated `predicciones_reales` table alongside the existing
manual `apuestas` table (never modifies or deletes rows from `apuestas`).

Zero extra odds-API calls:
- Reads real sportsbook lines directly from local caches (`cache_props_*.json`,
  `cache_sgo_events.json`) or directly from app.py scan results.
- Grades completed games automatically using free NBA.com gamelogs (via `nba_api`
  or local parquet cache).
"""

from __future__ import annotations

import glob
import json
import logging
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DB_DEFAULT_PATH = "apuestas_nba.db"

ODDS_MARKET_MAP = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_threes": "FG3M",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
}

SGO_STAT_MAP = {
    "points": "PTS",
    "rebounds": "REB",
    "assists": "AST",
    "threePointersMade": "FG3M",
    "points+rebounds+assists": "PRA",
    "points+rebounds": "PR",
    "points+assists": "PA",
    "rebounds+assists": "RA",
}


def normalize_player_name(name: str) -> str:
    """Normalize player names (strip accents, punctuation, suffixes) for robust matching."""
    if not name:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(name))
    no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    clean = re.sub(r"[^a-z0-9\s]", "", no_accents.lower())
    suffixes = {"jr", "sr", "ii", "iii", "iv", "v"}
    return " ".join(t for t in clean.split() if t not in suffixes)


def american_to_decimal(odds_val) -> Optional[float]:
    if odds_val is None or odds_val == "":
        return None
    try:
        val = float(str(odds_val).strip().replace("+", ""))
        if val == 0:
            return None
        if abs(val) < 50:
            return round(val, 3) if val > 1.0 else None
        if val > 0:
            return round((val / 100.0) + 1.0, 3)
        return round((100.0 / abs(val)) + 1.0, 3)
    except Exception:
        return None


def utc_to_nba_date(commence_time: Optional[str]) -> str:
    """
    Convert an ISO UTC commence_time (e.g. '2026-12-15T00:10:00Z') to NBA Eastern date
    ('2026-12-14') so it matches NBA.com GAME_DATE reliably.
    """
    if not commence_time:
        return datetime.now().strftime("%Y-%m-%d")
    try:
        s = str(commence_time).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_et = dt - timedelta(hours=5)
        return dt_et.strftime("%Y-%m-%d")
    except Exception:
        return str(commence_time)[:10]


def is_game_already_started(
    commence_time: Optional[str],
    game_date_et: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> bool:
    """
    Return True if the game has already started or is in the past.
    Prevents stale odds caches from polluting `predicciones_reales`.
    """
    ref_utc = now_utc or datetime.now(timezone.utc)
    if commence_time:
        try:
            s = str(commence_time).strip()
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt <= ref_utc
        except Exception:
            pass
    if game_date_et:
        try:
            today_et = (ref_utc - timedelta(hours=5)).strftime("%Y-%m-%d")
            return str(game_date_et)[:10] < today_et
        except Exception:
            pass
    return False


def get_cache_age_hours(updated_at_str: Optional[str]) -> Optional[float]:
    """Return age in hours of a local cache timestamp ('YYYY-MM-DD HH:MM')."""
    if not updated_at_str:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(str(updated_at_str).strip()[:19], fmt)
            return max(0.0, (datetime.now() - dt).total_seconds() / 3600.0)
        except Exception:
            continue
    return None


def init_live_predictions_table(db_path: str | Path = DB_DEFAULT_PATH):
    """Create `predicciones_reales` table if it does not exist. Leaves `apuestas` untouched."""
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS predicciones_reales (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            game_date TEXT NOT NULL,
            event_id TEXT,
            home_team TEXT,
            away_team TEXT,
            player_id INTEGER NOT NULL,
            player_name TEXT NOT NULL,
            stat TEXT NOT NULL,
            line REAL NOT NULL,
            over_odds REAL,
            under_odds REAL,
            best_book TEXT,
            is_two_way INTEGER DEFAULT 0,
            novig_over REAL,
            provider TEXT,
            model_version TEXT NOT NULL,
            projected REAL NOT NULL,
            prob_over REAL NOT NULL,
            prob_under REAL NOT NULL,
            recommended_side TEXT,
            ev_pct REAL,
            kelly_stake REAL,
            actual_value REAL,
            hit_over INTEGER,
            bet_result TEXT,
            profit_1u REAL,
            graded_at TEXT,
            UNIQUE(game_date, player_id, stat, line, model_version)
        )
        """
    )
    c.execute(
        "CREATE INDEX IF NOT EXISTS idx_pred_reales_pending ON predicciones_reales(game_date, actual_value)"
    )
    conn.commit()
    conn.close()


def upsert_predictions(records: list[dict], db_path: str | Path = DB_DEFAULT_PATH) -> int:
    """
    Upsert daily predictions into `predicciones_reales`.
    Never overwrites already-graded rows (`actual_value IS NOT NULL`).
    """
    if not records:
        return 0
    init_live_predictions_table(db_path)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for r in records:
        rows.append(
            (
                r.get("created_at") or now_str,
                str(r["game_date"])[:10],
                str(r.get("event_id") or ""),
                str(r.get("home_team") or ""),
                str(r.get("away_team") or ""),
                int(r.get("player_id") or 0),
                str(r["player_name"]),
                str(r["stat"]),
                float(r["line"]),
                float(r["over_odds"]) if r.get("over_odds") and float(r["over_odds"]) > 1.0 else None,
                float(r["under_odds"]) if r.get("under_odds") and float(r["under_odds"]) > 1.0 else None,
                str(r.get("best_book") or ""),
                1 if r.get("is_two_way") else 0,
                float(r["novig_over"]) if r.get("novig_over") is not None else None,
                str(r.get("provider") or ""),
                str(r.get("model_version") or "ridge_platt_v1"),
                float(r["projected"]),
                float(r["prob_over"]),
                float(r["prob_under"]),
                str(r.get("recommended_side") or "NONE"),
                float(r.get("ev_pct") or 0.0),
                float(r.get("kelly_stake") or 0.0),
            )
        )

    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    c.executemany(
        """
        INSERT INTO predicciones_reales (
            created_at, game_date, event_id, home_team, away_team,
            player_id, player_name, stat, line, over_odds, under_odds,
            best_book, is_two_way, novig_over, provider, model_version,
            projected, prob_over, prob_under, recommended_side, ev_pct, kelly_stake
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(game_date, player_id, stat, line, model_version) DO UPDATE SET
            created_at = excluded.created_at,
            event_id = excluded.event_id,
            home_team = excluded.home_team,
            away_team = excluded.away_team,
            over_odds = excluded.over_odds,
            under_odds = excluded.under_odds,
            best_book = excluded.best_book,
            is_two_way = excluded.is_two_way,
            novig_over = excluded.novig_over,
            provider = excluded.provider,
            projected = excluded.projected,
            prob_over = excluded.prob_over,
            prob_under = excluded.prob_under,
            recommended_side = excluded.recommended_side,
            ev_pct = excluded.ev_pct,
            kelly_stake = excluded.kelly_stake
        WHERE predicciones_reales.actual_value IS NULL
        """,
        rows,
    )
    affected = c.rowcount
    conn.commit()
    conn.close()
    return max(0, affected)


def _parse_odds_api_cache_event(event_data: dict) -> list[dict]:
    """Parse a single cached The Odds API event JSON into normalized prop dicts."""
    if not isinstance(event_data, dict):
        return []
    event_id = str(event_data.get("id") or "")
    home_team = str(event_data.get("home_team") or "")
    away_team = str(event_data.get("away_team") or "")
    commence_time = str(event_data.get("commence_time") or "")
    game_date = utc_to_nba_date(commence_time)

    grouped: dict[tuple, dict] = {}
    for bm in event_data.get("bookmakers", []):
        book_name = str(bm.get("title") or bm.get("key") or "Book")
        for mkt in bm.get("markets", []):
            stat = ODDS_MARKET_MAP.get(mkt.get("key", ""))
            if not stat:
                continue
            for out in mkt.get("outcomes", []):
                player = out.get("description")
                side = str(out.get("name") or "").strip().lower()
                point = out.get("point")
                price = out.get("price")
                if not player or point is None or not price:
                    continue
                try:
                    line_val = float(point)
                    price_val = float(price)
                except Exception:
                    continue
                if price_val <= 1.01:
                    continue

                key = (player, stat, line_val)
                rec = grouped.setdefault(
                    key,
                    {
                        "event_id": event_id,
                        "commence_time": commence_time,
                        "game_date": game_date,
                        "home_team": home_team,
                        "away_team": away_team,
                        "player_name": player,
                        "stat": stat,
                        "line": line_val,
                        "over_odds": 0.0,
                        "over_book": "N/A",
                        "under_odds": 0.0,
                        "under_book": "N/A",
                        "books": set(),
                        "provider": "The Odds API (cache)",
                    },
                )
                rec["books"].add(book_name)
                if side == "over" and price_val > rec["over_odds"]:
                    rec["over_odds"] = price_val
                    rec["over_book"] = book_name
                elif side == "under" and price_val > rec["under_odds"]:
                    rec["under_odds"] = price_val
                    rec["under_book"] = book_name

    results = []
    for rec in grouped.values():
        ov, un = rec["over_odds"], rec["under_odds"]
        is_two_way = ov > 1.01 and un > 1.01
        if is_two_way:
            p_o, p_u = 1.0 / ov, 1.0 / un
            novig_over = p_o / (p_o + p_u)
        elif ov > 1.01:
            novig_over = 1.0 / ov
        elif un > 1.01:
            novig_over = 1.0 - (1.0 / un)
        else:
            continue

        rec["is_two_way"] = is_two_way
        rec["novig_over"] = round(float(novig_over), 4)
        rec["books_seen"] = len(rec.pop("books"))
        results.append(rec)
    return results


def _parse_sgo_cache_event(ev: dict) -> list[dict]:
    """Parse a single cached SportsGameOdds event into normalized prop dicts."""
    if not isinstance(ev, dict):
        return []
    event_id = str(ev.get("eventID") or "")
    teams_obj = ev.get("teams", {})
    home_team = str(teams_obj.get("home", {}).get("names", {}).get("long") or "")
    away_team = str(teams_obj.get("away", {}).get("names", {}).get("long") or "")
    starts_at = str(ev.get("status", {}).get("startsAt") or "")
    game_date = utc_to_nba_date(starts_at)

    players_map = ev.get("players", {})
    odds_dict = ev.get("odds", {})
    if not isinstance(odds_dict, dict):
        return []

    grouped: dict[tuple, dict] = {}
    for odd in odds_dict.values():
        if not isinstance(odd, dict):
            continue
        if odd.get("betTypeID") != "ou" or odd.get("periodID") != "game":
            continue
        stat = SGO_STAT_MAP.get(odd.get("statID", ""))
        if not stat:
            continue
        entity_id = odd.get("statEntityID", "")
        if entity_id in ("all", "home", "away", ""):
            continue
        p_info = players_map.get(entity_id, {})
        player_name = p_info.get("name") or f"{p_info.get('firstName', '')} {p_info.get('lastName', '')}".strip()
        if not player_name:
            continue

        side = str(odd.get("sideID") or "").strip().lower()
        if side not in ("over", "under"):
            continue

        by_book = odd.get("byBookmaker", {})
        if not isinstance(by_book, dict):
            continue
        for book_key, bdata in by_book.items():
            if not isinstance(bdata, dict) or not bdata.get("available", True):
                continue
            line_raw = bdata.get("overUnder") or odd.get("bookOverUnder")
            odds_dec = american_to_decimal(bdata.get("odds"))
            if line_raw is None or not odds_dec or odds_dec <= 1.01:
                continue
            try:
                line_val = float(line_raw)
            except Exception:
                continue

            key = (player_name, stat, line_val)
            rec = grouped.setdefault(
                key,
                {
                    "event_id": event_id,
                    "commence_time": starts_at,
                    "game_date": game_date,
                    "home_team": home_team,
                    "away_team": away_team,
                    "player_name": player_name,
                    "stat": stat,
                    "line": line_val,
                    "over_odds": 0.0,
                    "over_book": "N/A",
                    "under_odds": 0.0,
                    "under_book": "N/A",
                    "books": set(),
                    "provider": "SportsGameOdds (cache)",
                },
            )
            rec["books"].add(book_key)
            if side == "over" and odds_dec > rec["over_odds"]:
                rec["over_odds"] = odds_dec
                rec["over_book"] = book_key
            elif side == "under" and odds_dec > rec["under_odds"]:
                rec["under_odds"] = odds_dec
                rec["under_book"] = book_key

    results = []
    for rec in grouped.values():
        ov, un = rec["over_odds"], rec["under_odds"]
        is_two_way = ov > 1.01 and un > 1.01
        if is_two_way:
            p_o, p_u = 1.0 / ov, 1.0 / un
            novig_over = p_o / (p_o + p_u)
        elif ov > 1.01:
            novig_over = 1.0 / ov
        elif un > 1.01:
            novig_over = 1.0 - (1.0 / un)
        else:
            continue
        rec["is_two_way"] = is_two_way
        rec["novig_over"] = round(float(novig_over), 4)
        rec["books_seen"] = len(rec.pop("books"))
        results.append(rec)
    return results


def load_cached_props_from_disk(
    base_dir: str | Path = ".",
    include_odds_api: bool = True,
    include_sgo: bool = True,
    only_dates: Optional[set[str]] = None,
) -> list[dict]:
    """
    Read real sportsbook prop lines directly from local JSON cache files (0 API calls).
    """
    base = Path(base_dir)
    all_props: list[dict] = []

    if include_odds_api:
        for fpath in sorted(glob.glob(str(base / "cache_props_*.json"))):
            try:
                with open(fpath, "r", encoding="utf-8") as fp:
                    payload = json.load(fp)
                parsed = _parse_odds_api_cache_event(payload.get("data", {}))
                all_props.extend(parsed)
            except Exception as e:
                logger.warning(f"Could not parse {fpath}: {e}")

    if include_sgo:
        sgo_path = base / "cache_sgo_events.json"
        if sgo_path.exists():
            try:
                with open(sgo_path, "r", encoding="utf-8") as fp:
                    payload = json.load(fp)
                for ev in payload.get("data", []):
                    all_props.extend(_parse_sgo_cache_event(ev))
            except Exception as e:
                logger.warning(f"Could not parse {sgo_path}: {e}")

    if only_dates:
        all_props = [p for p in all_props if p.get("game_date") in only_dates]

    return all_props


def grade_pending_predictions(
    db_path: str | Path = DB_DEFAULT_PATH,
    df_gamelogs: Optional[pd.DataFrame] = None,
    season: Optional[str] = None,
    cache_dir: str | Path = "data/cache/nba",
    fetch_nba_api: bool = True,
) -> dict:
    """
    Grade all ungraded predictions (`actual_value IS NULL`) in `predicciones_reales`
    using free NBA.com gamelogs (passed DataFrame, local parquet cache, or nba_api).
    """
    init_live_predictions_table(db_path)

    conn = sqlite3.connect(str(db_path))
    pending_df = pd.read_sql_query(
        "SELECT * FROM predicciones_reales WHERE actual_value IS NULL ORDER BY game_date ASC",
        conn,
    )
    if pending_df.empty:
        conn.close()
        return {"graded": 0, "still_pending": 0, "total_checked": 0, "message": "No hay predicciones pendientes."}

    # Gather box scores without spending any odds API credits
    from models.live_engine import ensure_enriched_gamelogs, load_local_historical_gamelogs

    logs_frames = []
    if df_gamelogs is not None and not df_gamelogs.empty:
        logs_frames.append(ensure_enriched_gamelogs(df_gamelogs))

    local_logs = load_local_historical_gamelogs(cache_dir=Path(cache_dir))
    if not local_logs.empty:
        logs_frames.append(local_logs)

    if fetch_nba_api and season:
        try:
            from nba_api.stats.endpoints import leaguegamelog
            raw = leaguegamelog.LeagueGameLog(
                season=season, player_or_team_abbreviation="P", timeout=30
            ).get_data_frames()[0]
            if not raw.empty:
                logs_frames.append(ensure_enriched_gamelogs(raw))
        except Exception as e:
            logger.warning(f"Could not fetch live NBA gamelogs for {season}: {e}")

    if not logs_frames:
        conn.close()
        return {
            "graded": 0,
            "still_pending": len(pending_df),
            "total_checked": len(pending_df),
            "message": "Sin gamelogs disponibles para calificar todavía.",
        }

    df_logs = pd.concat(logs_frames, ignore_index=True)
    if {"PLAYER_ID", "GAME_ID"}.issubset(df_logs.columns):
        df_logs = df_logs.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"], keep="first")
    df_logs["GAME_DATE_STR"] = pd.to_datetime(df_logs["GAME_DATE_DT"]).dt.strftime("%Y-%m-%d")
    df_logs["NORM_NAME"] = df_logs["PLAYER_NAME"].apply(normalize_player_name)

    # Index by (player_id, date_str) and (norm_name, date_str) for O(1) lookup
    by_pid_date: dict[tuple[int, str], dict] = {}
    by_name_date: dict[tuple[str, str], dict] = {}
    stat_cols = [c for c in ("PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA") if c in df_logs.columns]

    for row in df_logs[["PLAYER_ID", "NORM_NAME", "GAME_DATE_STR"] + stat_cols].to_dict(orient="records"):
        pid_key = (int(row["PLAYER_ID"]), row["GAME_DATE_STR"])
        name_key = (row["NORM_NAME"], row["GAME_DATE_STR"])
        by_pid_date[pid_key] = row
        by_name_date[name_key] = row

    graded_count = 0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    updates = []

    for row in pending_df.to_dict(orient="records"):
        gdate = str(row["game_date"])[:10]
        pid = int(row.get("player_id") or 0)
        norm_name = normalize_player_name(row.get("player_name", ""))
        stat = row["stat"]

        # Check exact date first, then +/- 1 day tolerance for UTC midnight edge cases
        try:
            base_dt = datetime.strptime(gdate, "%Y-%m-%d")
            candidate_dates = [
                gdate,
                (base_dt - timedelta(days=1)).strftime("%Y-%m-%d"),
                (base_dt + timedelta(days=1)).strftime("%Y-%m-%d"),
            ]
        except Exception:
            candidate_dates = [gdate]

        matched = None
        for d_try in candidate_dates:
            if pid > 0 and (pid, d_try) in by_pid_date:
                matched = by_pid_date[(pid, d_try)]
                break
            if norm_name and (norm_name, d_try) in by_name_date:
                matched = by_name_date[(norm_name, d_try)]
                break

        if matched is None or stat not in matched or pd.isna(matched[stat]):
            continue

        actual_val = float(matched[stat])
        line_val = float(row["line"])
        side = str(row.get("recommended_side") or "NONE").upper()
        ev_pct = float(row.get("ev_pct") or 0.0)

        if actual_val == line_val:
            hit_over = None
            bet_result = "PUSH" if (side in ("OVER", "UNDER") and ev_pct > 0) else "NO_BET"
            profit_1u = 0.0
        else:
            hit_over = 1 if actual_val > line_val else 0
            if side in ("OVER", "UNDER") and ev_pct > 0:
                won = (side == "OVER" and actual_val > line_val) or (side == "UNDER" and actual_val < line_val)
                odds_used = row["over_odds"] if side == "OVER" else row["under_odds"]
                odds_dec = float(odds_used) if (odds_used is not None and float(odds_used) > 1.01) else 1.91
                bet_result = "WIN" if won else "LOSS"
                profit_1u = round(odds_dec - 1.0, 4) if won else -1.0
            else:
                bet_result = "NO_BET"
                profit_1u = 0.0

        updates.append((actual_val, hit_over, bet_result, profit_1u, now_str, int(row["id"])))
        graded_count += 1

    if updates:
        c = conn.cursor()
        c.executemany(
            """
            UPDATE predicciones_reales
            SET actual_value = ?, hit_over = ?, bet_result = ?, profit_1u = ?, graded_at = ?
            WHERE id = ?
            """,
            updates,
        )
        conn.commit()

    still_pending = len(pending_df) - graded_count
    conn.close()
    return {
        "graded": graded_count,
        "still_pending": still_pending,
        "total_checked": len(pending_df),
        "message": f"Calificadas {graded_count} predicciones ({still_pending} siguen pendientes).",
    }


def _compute_ece(probs: np.ndarray, hits: np.ndarray, n_bins: int = 10) -> float:
    mask = ~(np.isnan(probs) | np.isnan(hits))
    probs, hits = probs[mask], hits[mask]
    if len(probs) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for i in range(n_bins):
        m = (probs >= edges[i]) & (probs <= edges[i + 1] if i == n_bins - 1 else probs < edges[i + 1])
        cnt = int(m.sum())
        if cnt > 0:
            ece += abs(float(probs[m].mean()) - float(hits[m].mean())) * cnt / total
    return float(ece)


def load_live_predictions_df(
    db_path: str | Path = DB_DEFAULT_PATH,
    model_version: Optional[str] = None,
) -> pd.DataFrame:
    """Load `predicciones_reales` table as a DataFrame."""
    init_live_predictions_table(db_path)
    conn = sqlite3.connect(str(db_path))
    if model_version and model_version != "Todos":
        df = pd.read_sql_query(
            "SELECT * FROM predicciones_reales WHERE model_version = ? ORDER BY game_date DESC, id DESC",
            conn,
            params=(model_version,),
        )
    else:
        df = pd.read_sql_query(
            "SELECT * FROM predicciones_reales ORDER BY game_date DESC, id DESC",
            conn,
        )
    conn.close()
    return df


def compute_live_performance(
    db_path: str | Path = DB_DEFAULT_PATH,
    model_version: Optional[str] = None,
    thresholds: tuple[float, ...] = (0.50, 0.55, 0.58, 0.60),
    only_main_lines: bool = False,
    min_odds: float = 1.75,
    max_odds: float = 2.30,
    min_prob_band: Optional[float] = None,
    max_prob_band: Optional[float] = None,
) -> dict:
    """
    Compute real-world accumulated metrics (MAE, Bias, ECE, Hit Rate, ROI on real odds)
    by stat and by confidence threshold from graded `predicciones_reales`.

    When `only_main_lines=True`, restricts evaluation to balanced 2-way lines whose
    both over_odds and under_odds fall within [min_odds, max_odds] (default 1.75-2.30).
    When `min_prob_band` / `max_prob_band` are given, filters rows to that model
    confidence band (e.g. 0.58 to 0.72).
    """
    df = load_live_predictions_df(db_path=db_path, model_version=model_version)
    if df.empty:
        return {
            "summary": {"n_total": 0, "n_graded": 0, "n_pending": 0, "n_graded_days": 0, "n_total_days": 0},
            "by_stat": pd.DataFrame(),
            "by_threshold": pd.DataFrame(),
            "by_date": pd.DataFrame(),
            "df": df,
        }

    if only_main_lines:
        ov = pd.to_numeric(df["over_odds"], errors="coerce")
        un = pd.to_numeric(df["under_odds"], errors="coerce")
        main_mask = (df["is_two_way"] == 1) & ov.between(min_odds, max_odds) & un.between(min_odds, max_odds)
        df = df.loc[main_mask].copy()

    if not df.empty and (min_prob_band is not None or max_prob_band is not None):
        p_side_all = np.maximum(
            pd.to_numeric(df["prob_over"], errors="coerce").fillna(0.5),
            pd.to_numeric(df["prob_under"], errors="coerce").fillna(0.5),
        )
        band_mask = pd.Series(True, index=df.index)
        if min_prob_band is not None:
            band_mask &= p_side_all >= float(min_prob_band)
        if max_prob_band is not None:
            band_mask &= p_side_all <= float(max_prob_band)
        df = df.loc[band_mask].copy()

    if df.empty:
        return {
            "summary": {"n_total": 0, "n_graded": 0, "n_pending": 0, "n_graded_days": 0, "n_total_days": 0},
            "by_stat": pd.DataFrame(),
            "by_threshold": pd.DataFrame(),
            "by_date": pd.DataFrame(),
            "df": df,
        }

    graded = df[df["actual_value"].notna()].copy()
    n_total = len(df)
    n_graded = len(graded)
    n_pending = n_total - n_graded
    n_total_days = int(df["game_date"].nunique())
    n_graded_days = int(graded["game_date"].nunique()) if not graded.empty else 0

    if graded.empty:
        return {
            "summary": {
                "n_total": n_total,
                "n_graded": 0,
                "n_pending": n_pending,
                "n_graded_days": 0,
                "n_total_days": n_total_days,
            },
            "by_stat": pd.DataFrame(),
            "by_threshold": pd.DataFrame(),
            "by_date": pd.DataFrame(),
            "df": df,
        }

    # Helper to evaluate any subset using real saved odds (fallback 1.91)
    def _eval_subset(sub: pd.DataFrame, min_prob: Optional[float] = None) -> dict:
        prob_o = sub["prob_over"].astype(float).to_numpy()
        prob_u = sub["prob_under"].astype(float).to_numpy()
        p_side = np.maximum(prob_o, prob_u)
        bet_over = prob_o >= prob_u

        if min_prob is not None:
            mask = p_side >= min_prob
        else:
            mask = np.ones(len(sub), dtype=bool)

        s = sub.loc[mask]
        if s.empty:
            return {
                "n_bets": 0,
                "avg_prob": 0.0,
                "hit_rate": 0.0,
                "roi_pct": 0.0,
                "profit_1u": 0.0,
                "ev_gap_pct": 0.0,
            }

        p_o = s["prob_over"].astype(float).to_numpy()
        p_u = s["prob_under"].astype(float).to_numpy()
        b_ov = p_o >= p_u
        p_s = np.where(b_ov, p_o, p_u)

        actuals = s["actual_value"].astype(float).to_numpy()
        lines = s["line"].astype(float).to_numpy()
        is_push = actuals == lines
        won = np.where(b_ov, actuals > lines, actuals < lines)

        ov_odds = pd.to_numeric(s["over_odds"], errors="coerce").fillna(1.91).to_numpy()
        un_odds = pd.to_numeric(s["under_odds"], errors="coerce").fillna(1.91).to_numpy()
        odds_s = np.where(b_ov, ov_odds, un_odds)
        odds_s = np.where(odds_s > 1.01, odds_s, 1.91)

        returns = np.where(is_push, 0.0, np.where(won, odds_s - 1.0, -1.0))
        ev_pred = p_s * odds_s - 1.0
        non_push = ~is_push

        return {
            "n_bets": int(len(s)),
            "avg_prob": float(p_s.mean()),
            "hit_rate": float(won[non_push].mean()) if non_push.any() else 0.0,
            "roi_pct": float(returns.mean() * 100.0),
            "profit_1u": float(returns.sum()),
            "ev_gap_pct": float((ev_pred.mean() - returns.mean()) * 100.0),
        }

    # Global metrics
    err = graded["projected"] - graded["actual_value"]
    non_push_g = graded[graded["hit_over"].notna()]
    brier = float(((non_push_g["prob_over"] - non_push_g["hit_over"]) ** 2).mean()) if not non_push_g.empty else 0.0
    ece = _compute_ece(
        non_push_g["prob_over"].to_numpy(dtype=float),
        non_push_g["hit_over"].to_numpy(dtype=float),
    ) if not non_push_g.empty else 0.0

    # Actionable bets (where model had +EV)
    bets_df = graded[graded["bet_result"].isin(["WIN", "LOSS", "PUSH"])]
    won_bets = (bets_df["bet_result"] == "WIN").sum()
    decided_bets = bets_df["bet_result"].isin(["WIN", "LOSS"]).sum()
    bet_hit = float(won_bets / decided_bets) if decided_bets > 0 else 0.0
    bet_profit = float(bets_df["profit_1u"].fillna(0.0).sum()) if not bets_df.empty else 0.0
    bet_roi = float((bet_profit / len(bets_df)) * 100.0) if len(bets_df) > 0 else 0.0

    # Also compute optimal band (58%-72%) KPIs on graded rows (real saved odds)
    p_side_g = np.maximum(
        graded["prob_over"].astype(float).to_numpy(),
        graded["prob_under"].astype(float).to_numpy(),
    )
    band_sub = graded.loc[(p_side_g >= 0.58) & (p_side_g <= 0.72)]
    band_58_72 = _eval_subset(band_sub, min_prob=None) if not band_sub.empty else {
        "n_bets": 0, "avg_prob": 0.0, "hit_rate": 0.0, "roi_pct": 0.0, "profit_1u": 0.0, "ev_gap_pct": 0.0
    }

    summary = {
        "n_total": n_total,
        "n_graded": n_graded,
        "n_pending": n_pending,
        "n_graded_days": n_graded_days,
        "n_total_days": n_total_days,
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "bias": float(err.mean()),
        "brier_over": brier,
        "ece": ece,
        "hit_rate_over": float(non_push_g["hit_over"].mean()) if not non_push_g.empty else 0.0,
        "bet_n": int(len(bets_df)),
        "bet_hit_rate": bet_hit,
        "roi_pct": bet_roi,
        "profit_1u": bet_profit,
        "band_58_72": band_58_72,
    }

    # By Stat
    stat_rows = []
    for stat, g in graded.groupby("stat"):
        e_s = g["projected"] - g["actual_value"]
        np_s = g[g["hit_over"].notna()]
        ev_all = _eval_subset(g, min_prob=0.55)
        stat_rows.append(
            {
                "Stat": stat,
                "Calificadas": len(g),
                "MAE": round(float(e_s.abs().mean()), 2),
                "Bias": round(float(e_s.mean()), 2),
                "ECE": round(
                    _compute_ece(np_s["prob_over"].to_numpy(float), np_s["hit_over"].to_numpy(float)), 4
                ) if not np_s.empty else 0.0,
                "Hit OVER %": round(float(np_s["hit_over"].mean() * 100.0), 1) if not np_s.empty else 0.0,
                "Bets (>=55%)": ev_all["n_bets"],
                "Bet Hit %": round(ev_all["hit_rate"] * 100.0, 1),
                "ROI %": round(ev_all["roi_pct"], 2),
                "Profit (1U)": round(ev_all["profit_1u"], 2),
            }
        )
    by_stat_df = pd.DataFrame(stat_rows)

    # By Threshold (real saved odds)
    thr_rows = []
    for thr in thresholds:
        m = _eval_subset(graded, min_prob=thr)
        label = "All Picks (>= 50%)" if thr <= 0.50 else f"Prob >= {int(round(thr * 100))}%"
        thr_rows.append(
            {
                "Umbral": label,
                "Bets": m["n_bets"],
                "% Líneas": round(m["n_bets"] / len(graded) * 100.0, 1) if len(graded) > 0 else 0.0,
                "Avg Prob %": round(m["avg_prob"] * 100.0, 1),
                "Hit Rate %": round(m["hit_rate"] * 100.0, 1),
                "ROI Real %": round(m["roi_pct"], 2),
                "Profit (1U)": round(m["profit_1u"], 2),
                "EV Gap %": round(m["ev_gap_pct"], 2),
            }
        )
    by_threshold_df = pd.DataFrame(thr_rows)

    # By Date (independent graded game days toward 30-day calibration target)
    date_rows = []
    for gdate, gd in graded.groupby("game_date"):
        e_d = gd["projected"] - gd["actual_value"]
        np_d = gd[gd["hit_over"].notna()]
        ev_band = _eval_subset(gd, min_prob=0.58)
        date_rows.append(
            {
                "Fecha": str(gdate),
                "Calificadas": len(gd),
                "MAE": round(float(e_d.abs().mean()), 2),
                "Bias": round(float(e_d.mean()), 2),
                "Hit OVER %": round(float(np_d["hit_over"].mean() * 100.0), 1) if not np_d.empty else 0.0,
                "Bets (>=58%)": ev_band["n_bets"],
                "Hit (>=58%) %": round(ev_band["hit_rate"] * 100.0, 1),
                "ROI (>=58%) %": round(ev_band["roi_pct"], 2),
                "Profit (1U)": round(ev_band["profit_1u"], 2),
            }
        )
    by_date_df = pd.DataFrame(date_rows).sort_values("Fecha", ascending=False).reset_index(drop=True) if date_rows else pd.DataFrame()

    return {
        "summary": summary,
        "by_stat": by_stat_df,
        "by_threshold": by_threshold_df,
        "by_date": by_date_df,
        "df": df,
    }


# ==========================================================
# MODO AUDITORÍA Y AUTOCALIFICACIÓN PARA TABLA `apuestas`
# ==========================================================

APUESTAS_EXTRA_COLUMNS: list[tuple[str, str]] = [
    ("game_date", "TEXT"),
    ("commence_time_utc", "TEXT"),
    ("player_id", "INTEGER"),
    ("player_name", "TEXT"),
    ("team_home", "TEXT"),
    ("team_away", "TEXT"),
    ("market_type", "TEXT"),
    ("stat", "TEXT"),
    ("side", "TEXT"),
    ("line", "REAL"),
    ("actual_value", "REAL"),
    ("graded_source", "TEXT"),
    ("locked_at", "TEXT"),
    ("is_test", "INTEGER DEFAULT 0"),
]


def migrate_apuestas_table(db_path: str | Path = DB_DEFAULT_PATH):
    """
    Safely migrate `apuestas` table using ALTER TABLE ADD COLUMN (idempotent).
    Never modifies existing values of already closed bets; tags closed rows with
    `graded_source = 'legacy'` only when NULL.
    """
    conn = sqlite3.connect(str(db_path))
    c = conn.cursor()
    c.execute(
        """
        CREATE TABLE IF NOT EXISTS apuestas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha TEXT,
            tipo TEXT,
            seleccion TEXT,
            cuota REAL,
            stake REAL,
            estado TEXT DEFAULT 'Pendiente',
            ganancia_neta REAL DEFAULT 0.0
        )
        """
    )
    existing_cols = {row[1] for row in c.execute("PRAGMA table_info(apuestas)").fetchall()}
    for col_name, col_type in APUESTAS_EXTRA_COLUMNS:
        if col_name not in existing_cols:
            c.execute(f"ALTER TABLE apuestas ADD COLUMN {col_name} {col_type}")

    # Mark already-closed legacy bets without altering their result or profit
    c.execute(
        """
        UPDATE apuestas
        SET graded_source = 'legacy',
            locked_at = COALESCE(locked_at, fecha)
        WHERE estado IN ('Ganada', 'Perdida', 'Push', 'Nula')
          AND graded_source IS NULL
        """
    )
    conn.commit()
    conn.close()


def can_delete_user_bet(row_dict: dict, now_utc: Optional[datetime] = None) -> tuple[bool, str]:
    """
    Audit Mode deletion rule for `apuestas`:
    - Explicit test bets (`is_test == 1`) may always be deleted.
    - Closed bets (`Ganada`, `Perdida`, `Push`, `Nula`) can NEVER be deleted.
    - Pending bets whose game has already started/passed can NEVER be deleted.
    - Only `Pendiente` bets BEFORE tip-off may be deleted (misclick protection).
    """
    if int(row_dict.get("is_test") or 0) == 1:
        return True, "Apuesta marcada como test al crearse."

    estado = str(row_dict.get("estado") or "Pendiente").strip()
    if estado != "Pendiente":
        return False, f"Bloqueado (Modo Auditoría): apuesta cerrada ({estado})."

    commence = row_dict.get("commence_time_utc")
    gdate = row_dict.get("game_date")
    if commence or gdate:
        if is_game_already_started(commence, gdate, now_utc=now_utc):
            return False, "Bloqueado (Modo Auditoría): el partido ya comenzó o finalizó."
        return True, "Permitido: pendiente antes del inicio del partido."

    # Legacy pending bet without commence_time_utc: check creation date vs today ET
    fecha_str = str(row_dict.get("fecha") or "")[:10]
    ref_utc = now_utc or datetime.now(timezone.utc)
    today_et = (ref_utc - timedelta(hours=5)).strftime("%Y-%m-%d")
    if fecha_str and fecha_str < today_et:
        return False, f"Bloqueado (Modo Auditoría): apuesta pendiente de fecha pasada ({fecha_str})."
    return True, "Permitido: pendiente del día antes del inicio."


def _parse_bet_fields(row_dict: dict) -> dict:
    """
    Return structured fields for a user bet. Uses stored columns when present,
    falling back to deterministic regex parsing for legacy rows.
    """
    out = {
        "game_date": str(row_dict.get("game_date") or "")[:10] or str(row_dict.get("fecha") or "")[:10],
        "player_id": int(row_dict["player_id"]) if pd.notna(row_dict.get("player_id")) and row_dict.get("player_id") else 0,
        "player_name": str(row_dict.get("player_name") or "").strip(),
        "team_home": str(row_dict.get("team_home") or "").strip(),
        "team_away": str(row_dict.get("team_away") or "").strip(),
        "market_type": str(row_dict.get("market_type") or "").strip().upper(),
        "stat": str(row_dict.get("stat") or "").strip().upper(),
        "side": str(row_dict.get("side") or "").strip(),
        "line": float(row_dict["line"]) if pd.notna(row_dict.get("line")) else None,
    }
    if out["market_type"]:
        return out

    tipo = str(row_dict.get("tipo") or "")
    sel = str(row_dict.get("seleccion") or "").strip()
    # Strip trailing bookmaker tag "(FanDuel)" / "(N/A)"
    sel_clean = re.sub(r"\s*\([^)]*\)\s*$", "", sel).strip()

    if "parlay" in tipo.lower():
        out["market_type"] = "PARLAY"
        return out

    # Pattern 1: Player Prop -> "Player Name - OVER 25.5 PRA"
    m_prop = re.match(
        r"^(.+?)\s*-\s*(OVER|UNDER)\s+([0-9]+(?:\.[0-9]+)?)\s+(PTS|REB|AST|FG3M|PRA|PR|PA|RA)$",
        sel_clean,
        re.IGNORECASE,
    )
    if m_prop:
        out["market_type"] = "PROP"
        out["player_name"] = m_prop.group(1).strip()
        out["side"] = m_prop.group(2).upper()
        out["line"] = float(m_prop.group(3))
        out["stat"] = m_prop.group(4).upper()
        return out

    # Pattern 2: Total -> "OVER 224.5 Pts" or "UNDER 210.5 Pts"
    m_tot = re.match(r"^(OVER|UNDER)\s+([0-9]+(?:\.[0-9]+)?)\s*(?:Pts|Points)?$", sel_clean, re.IGNORECASE)
    if m_tot:
        out["market_type"] = "TOTAL"
        out["side"] = m_tot.group(1).upper()
        out["line"] = float(m_tot.group(2))
        return out

    # Pattern 3: Moneyline -> "Boston Celtics ML"
    m_ml = re.match(r"^(.+?)\s+ML$", sel_clean, re.IGNORECASE)
    if m_ml:
        out["market_type"] = "ML"
        out["side"] = m_ml.group(1).strip()
        return out

    # Pattern 4: Spread -> "Chicago Bulls +8.2" or "Memphis Grizzlies -1.5"
    m_sp = re.match(r"^(.+?)\s+([+-][0-9]+(?:\.[0-9]+)?)$", sel_clean)
    if m_sp:
        out["market_type"] = "SPREAD"
        out["side"] = m_sp.group(1).strip()
        out["line"] = float(m_sp.group(2))
        return out

    return out


def _normalize_team_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name or "").lower())


def grade_user_bets(
    db_path: str | Path = DB_DEFAULT_PATH,
    df_player_gamelogs: Optional[pd.DataFrame] = None,
    df_team_gamelogs: Optional[pd.DataFrame] = None,
    season: Optional[str] = "2026-27",
    cache_dir: str | Path = "data/cache/nba",
    fetch_nba_api: bool = True,
    dry_run: bool = False,
) -> dict:
    """
    Automatically grade all `Pendiente` bets in `apuestas` using official NBA.com box scores
    (free via `nba_api` / local parquet cache, 0 odds-API credits).

    - PROP: grades from player gamelog; if player's team played that date and player logged
      0 minutes / DNP, settles as `Push` (Void, 0.00 profit).
    - ML / SPREAD / TOTAL: grades from official team game scores (`LeagueGameLog('T')`).
    - When `dry_run=True`, returns detailed preview without modifying SQLite.
    """
    migrate_apuestas_table(db_path)

    conn = sqlite3.connect(str(db_path))
    pending_df = pd.read_sql_query(
        "SELECT * FROM apuestas WHERE estado = 'Pendiente' ORDER BY id ASC",
        conn,
    )
    if pending_df.empty:
        conn.close()
        return {"graded": 0, "still_pending": 0, "details": [], "message": "No hay apuestas pendientes."}

    from models.live_engine import ensure_enriched_gamelogs, load_local_historical_gamelogs

    # 1. Load player gamelogs
    p_frames = []
    if df_player_gamelogs is not None and not df_player_gamelogs.empty:
        p_frames.append(ensure_enriched_gamelogs(df_player_gamelogs))
    local_p = load_local_historical_gamelogs(cache_dir=Path(cache_dir))
    if not local_p.empty:
        p_frames.append(local_p)
    if fetch_nba_api and season:
        try:
            from nba_api.stats.endpoints import leaguegamelog
            raw_p = leaguegamelog.LeagueGameLog(
                season=season, player_or_team_abbreviation="P", timeout=35
            ).get_data_frames()[0]
            if not raw_p.empty:
                p_frames.append(ensure_enriched_gamelogs(raw_p))
                player_pq = Path(cache_dir) / f"gamelog_{season}_P.parquet"
                player_pq.parent.mkdir(parents=True, exist_ok=True)
                raw_p.to_parquet(player_pq)
        except Exception as e:
            logger.warning(f"Could not fetch NBA player gamelogs for {season}: {e}")

    df_p = pd.concat(p_frames, ignore_index=True) if p_frames else pd.DataFrame()
    if not df_p.empty:
        if {"PLAYER_ID", "GAME_ID"}.issubset(df_p.columns):
            df_p = df_p.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"], keep="first")
        df_p["GAME_DATE_STR"] = pd.to_datetime(df_p["GAME_DATE_DT"]).dt.strftime("%Y-%m-%d")
        df_p["NORM_NAME"] = df_p["PLAYER_NAME"].apply(normalize_player_name)

    # 2. Load team gamelogs (for ML / SPREAD / TOTAL and DNP detection)
    t_frames = []
    if df_team_gamelogs is not None and not df_team_gamelogs.empty:
        t_frames.append(df_team_gamelogs.copy())
    team_pq = Path(cache_dir) / f"gamelog_{season}_T.parquet" if season else None
    if team_pq and team_pq.exists():
        try:
            t_frames.append(pd.read_parquet(team_pq))
        except Exception:
            pass
    if fetch_nba_api and season:
        try:
            from nba_api.stats.endpoints import leaguegamelog
            raw_t = leaguegamelog.LeagueGameLog(
                season=season, player_or_team_abbreviation="T", timeout=35
            ).get_data_frames()[0]
            if not raw_t.empty:
                t_frames.append(raw_t)
                if team_pq:
                    team_pq.parent.mkdir(parents=True, exist_ok=True)
                    raw_t.to_parquet(team_pq)
        except Exception as e:
            logger.warning(f"Could not fetch NBA team gamelogs for {season}: {e}")

    df_t = pd.concat(t_frames, ignore_index=True) if t_frames else pd.DataFrame()
    if not df_t.empty:
        if {"TEAM_ID", "GAME_ID"}.issubset(df_t.columns):
            df_t = df_t.drop_duplicates(subset=["TEAM_ID", "GAME_ID"], keep="first")
        df_t["GAME_DATE_STR"] = pd.to_datetime(df_t["GAME_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        df_t["PTS"] = pd.to_numeric(df_t["PTS"], errors="coerce")

    # Build fast lookup maps for players
    by_pid_date: dict[tuple[int, str], dict] = {}
    by_name_date: dict[tuple[str, str], dict] = {}
    player_latest_team: dict[str, str] = {}
    stat_cols = [c for c in ("PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA", "MIN_NUM") if not df_p.empty and c in df_p.columns]
    if not df_p.empty:
        df_p_sorted = df_p.sort_values("GAME_DATE_DT")
        for r in df_p_sorted[["PLAYER_ID", "NORM_NAME", "GAME_DATE_STR", "TEAM_ABBREVIATION"] + stat_cols].to_dict(orient="records"):
            by_pid_date[(int(r["PLAYER_ID"]), r["GAME_DATE_STR"])] = r
            by_name_date[(r["NORM_NAME"], r["GAME_DATE_STR"])] = r
            if r.get("TEAM_ABBREVIATION"):
                player_latest_team[r["NORM_NAME"]] = str(r["TEAM_ABBREVIATION"]).upper()

    # Build fast lookup maps for team games (pair each GAME_ID's 2 rows to get opponent score)
    team_games_by_key_date: dict[tuple[str, str], dict] = {}
    if not df_t.empty and "GAME_ID" in df_t.columns:
        for gid, grp in df_t.groupby("GAME_ID"):
            if len(grp) < 2:
                continue
            rows_g = grp.to_dict(orient="records")
            for idx_r, r_self in enumerate(rows_g):
                r_opp = rows_g[1 - idx_r]
                d_str = r_self["GAME_DATE_STR"]
                pts_self = float(r_self["PTS"])
                pts_opp = float(r_opp["PTS"])
                info = {
                    "game_id": gid,
                    "game_date": d_str,
                    "team_name": str(r_self.get("TEAM_NAME", "")),
                    "team_abbr": str(r_self.get("TEAM_ABBREVIATION", "")).upper(),
                    "opp_name": str(r_opp.get("TEAM_NAME", "")),
                    "opp_abbr": str(r_opp.get("TEAM_ABBREVIATION", "")).upper(),
                    "team_pts": pts_self,
                    "opp_pts": pts_opp,
                    "margin": pts_self - pts_opp,
                    "total_pts": pts_self + pts_opp,
                }
                for k in (
                    _normalize_team_key(info["team_name"]),
                    _normalize_team_key(info["team_abbr"]),
                    _normalize_team_key(info["team_name"].split()[-1] if info["team_name"] else ""),
                ):
                    if k:
                        team_games_by_key_date[(k, d_str)] = info

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    graded_count = 0
    details = []
    updates = []

    for row in pending_df.to_dict(orient="records"):
        bid = int(row["id"])
        stake = float(row["stake"])
        cuota = float(row["cuota"])
        parsed = _parse_bet_fields(row)
        mtype = parsed["market_type"]
        gdate = parsed["game_date"]

        # Safety: if structured commence_time_utc is in the future, never grade prematurely
        commence_utc = row.get("commence_time_utc")
        has_explicit_gdate = bool(str(row.get("game_date") or "").strip())
        if commence_utc and not is_game_already_started(commence_utc, gdate):
            details.append(
                {
                    "id": bid,
                    "seleccion": row["seleccion"],
                    "cuota": cuota,
                    "stake": stake,
                    "market_type": mtype,
                    "resultado": "Pendiente",
                    "actual_value": None,
                    "ganancia_neta": 0.0,
                    "nota": "Partido aún no comienza",
                }
            )
            continue

        # Candidate dates:
        # - Structured bets (`game_date` explicitly stored): STRICT exact NBA ET date only (never prior day).
        # - Legacy bets without `game_date`: exact creation date, plus prior day ONLY if placed before 06:00 local time.
        try:
            base_dt = datetime.strptime(gdate, "%Y-%m-%d")
            if has_explicit_gdate:
                cand_dates = [gdate]
            else:
                fecha_full = str(row.get("fecha") or "")
                hour_created = 12
                if len(fecha_full) >= 13:
                    try:
                        hour_created = int(fecha_full[11:13])
                    except Exception:
                        hour_created = 12
                if hour_created < 6:
                    cand_dates = [gdate, (base_dt - timedelta(days=1)).strftime("%Y-%m-%d")]
                else:
                    cand_dates = [gdate]
        except Exception:
            cand_dates = [gdate]

        new_state = None
        actual_val = None
        note = ""
        matched_date = gdate

        if mtype == "PROP":
            pid = parsed["player_id"]
            norm_p = normalize_player_name(parsed["player_name"])
            stat = parsed["stat"]
            side = parsed["side"].upper()
            line = parsed["line"]

            p_box = None
            for d_try in cand_dates:
                if pid > 0 and (pid, d_try) in by_pid_date:
                    p_box = by_pid_date[(pid, d_try)]
                    matched_date = d_try
                    break
                if norm_p and (norm_p, d_try) in by_name_date:
                    p_box = by_name_date[(norm_p, d_try)]
                    matched_date = d_try
                    break

            if p_box is not None and stat in p_box and pd.notna(p_box[stat]):
                min_played = float(p_box.get("MIN_NUM", 1.0) or 0.0)
                if min_played <= 0.0:
                    new_state = "Push"
                    actual_val = 0.0
                    note = f"DNP / 0 min ({matched_date})"
                else:
                    actual_val = float(p_box[stat])
                    if actual_val == line:
                        new_state = "Push"
                    elif (side == "OVER" and actual_val > line) or (side == "UNDER" and actual_val < line):
                        new_state = "Ganada"
                    else:
                        new_state = "Perdida"
                    note = f"{stat}={actual_val:.0f} vs {side} {line} ({matched_date})"
            else:
                # Check if player's team played on any candidate date -> DNP Void/Push
                team_abbr = player_latest_team.get(norm_p, "")
                team_keys = [
                    _normalize_team_key(team_abbr),
                    _normalize_team_key(parsed["team_home"]),
                    _normalize_team_key(parsed["team_away"]),
                ]
                team_played = None
                for d_try in cand_dates:
                    for tk in team_keys:
                        if tk and (tk, d_try) in team_games_by_key_date:
                            team_played = team_games_by_key_date[(tk, d_try)]
                            matched_date = d_try
                            break
                    if team_played:
                        break
                if team_played is not None:
                    new_state = "Push"
                    actual_val = None
                    note = f"DNP (equipo {team_played['team_abbr']} jugó el {matched_date}, jugador no disputó minutos)"
                else:
                    note = "Partido aún no finalizado o jugador sin registro NBA en esa fecha"

        elif mtype in ("ML", "SPREAD"):
            t_key = _normalize_team_key(parsed["side"])
            t_nick = _normalize_team_key(parsed["side"].split()[-1]) if parsed["side"] else ""
            tg = None
            for d_try in cand_dates:
                if (t_key, d_try) in team_games_by_key_date:
                    tg = team_games_by_key_date[(t_key, d_try)]
                    matched_date = d_try
                    break
                if t_nick and (t_nick, d_try) in team_games_by_key_date:
                    tg = team_games_by_key_date[(t_nick, d_try)]
                    matched_date = d_try
                    break

            if tg is not None:
                margin = tg["margin"]
                actual_val = float(margin)
                if mtype == "ML":
                    new_state = "Ganada" if margin > 0 else ("Perdida" if margin < 0 else "Push")
                    note = f"{tg['team_abbr']} {int(tg['team_pts'])}-{int(tg['opp_pts'])} {tg['opp_abbr']} ({matched_date})"
                else:
                    line = float(parsed["line"])
                    adj = margin + line
                    new_state = "Ganada" if adj > 0 else ("Perdida" if adj < 0 else "Push")
                    note = f"{tg['team_abbr']} {int(tg['team_pts'])}-{int(tg['opp_pts'])} {tg['opp_abbr']} (margen {margin:+.0f}, línea {line:+.1f}, {matched_date})"
            else:
                note = "Partido de equipo aún no finalizado en NBA.com"

        elif mtype == "TOTAL":
            tk_h = _normalize_team_key(parsed["team_home"])
            tk_a = _normalize_team_key(parsed["team_away"])
            tg = None
            for d_try in cand_dates:
                for tk in (tk_h, tk_a):
                    if tk and (tk, d_try) in team_games_by_key_date:
                        tg = team_games_by_key_date[(tk, d_try)]
                        matched_date = d_try
                        break
                if tg:
                    break
            if tg is not None:
                tot = tg["total_pts"]
                actual_val = float(tot)
                line = float(parsed["line"])
                side = parsed["side"].upper()
                if tot == line:
                    new_state = "Push"
                elif (side == "OVER" and tot > line) or (side == "UNDER" and tot < line):
                    new_state = "Ganada"
                else:
                    new_state = "Perdida"
                note = f"{tg['team_abbr']}/{tg['opp_abbr']} Total={int(tot)} vs {side} {line} ({matched_date})"
            else:
                note = "Partido aún no finalizado en NBA.com"
        else:
            note = f"Tipo '{mtype or row.get('tipo')}' no autocalificable aún"

        if new_state is not None:
            if new_state == "Ganada":
                ganancia = round(stake * (cuota - 1.0), 2)
            elif new_state == "Perdida":
                ganancia = round(-stake, 2)
            else:
                ganancia = 0.0
            graded_count += 1
            updates.append(
                (
                    new_state,
                    ganancia,
                    actual_val,
                    "nba_api",
                    now_str,
                    matched_date,
                    parsed["market_type"] or None,
                    parsed["player_name"] or None,
                    parsed["stat"] or None,
                    parsed["side"] or None,
                    parsed["line"],
                    bid,
                )
            )
            details.append(
                {
                    "id": bid,
                    "seleccion": row["seleccion"],
                    "cuota": cuota,
                    "stake": stake,
                    "market_type": mtype,
                    "resultado": new_state,
                    "actual_value": actual_val,
                    "ganancia_neta": ganancia,
                    "nota": note,
                }
            )
        else:
            details.append(
                {
                    "id": bid,
                    "seleccion": row["seleccion"],
                    "cuota": cuota,
                    "stake": stake,
                    "market_type": mtype,
                    "resultado": "Pendiente",
                    "actual_value": None,
                    "ganancia_neta": 0.0,
                    "nota": note,
                }
            )

    if updates and not dry_run:
        c = conn.cursor()
        c.executemany(
            """
            UPDATE apuestas
            SET estado = ?,
                ganancia_neta = ?,
                actual_value = ?,
                graded_source = ?,
                locked_at = ?,
                game_date = COALESCE(game_date, ?),
                market_type = COALESCE(market_type, ?),
                player_name = COALESCE(player_name, ?),
                stat = COALESCE(stat, ?),
                side = COALESCE(side, ?),
                line = COALESCE(line, ?)
            WHERE id = ? AND estado = 'Pendiente'
            """,
            updates,
        )
        conn.commit()

    still_pending = len(pending_df) - graded_count
    conn.close()
    return {
        "graded": graded_count,
        "still_pending": still_pending,
        "details": details,
        "message": (
            f"[DRY RUN] Se calificarían {graded_count} apuestas ({still_pending} seguirían pendientes)."
            if dry_run
            else f"Calificadas {graded_count} apuestas con NBA.com ({still_pending} siguen pendientes)."
        ),
    }


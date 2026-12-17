#!/usr/bin/env python
"""
Offline Live Prediction Logger & Next-Day Auto-Grader (0 Odds API Credits).

Usage:
    python scripts/grade_live.py --log          # Log predictions from local cache_props_*.json / cache_sgo_events.json
    python scripts/grade_live.py --grade        # Grade pending rows using free NBA gamelogs
    python scripts/grade_live.py --summary      # Print accumulated real-world performance
    python scripts/grade_live.py --log --grade --summary
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtesting.live_tracker import (
    DB_DEFAULT_PATH,
    compute_live_performance,
    grade_pending_predictions,
    is_game_already_started,
    load_cached_props_from_disk,
    normalize_player_name,
    upsert_predictions,
)
from models.live_engine import (
    ALL_PROP_STATS,
    LivePropEngine,
    load_local_historical_gamelogs,
    load_local_team_metrics,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def _ev_and_kelly(prob: float, odds_dec: float, bankroll: float = 200.0, kelly_frac: float = 0.25) -> tuple[float, float]:
    if not odds_dec or odds_dec <= 1.01 or prob <= 0.0:
        return -999.0, 0.0
    ev_pct = ((prob * (odds_dec - 1.0)) - (1.0 - prob)) * 100.0
    b = odds_dec - 1.0
    kelly_full = ((b * prob) - (1.0 - prob)) / b
    stake = max(0.0, kelly_full * kelly_frac * bankroll)
    return ev_pct, stake


def log_from_local_caches(
    db_path: str = DB_DEFAULT_PATH,
    season: str = "2026-27",
    cache_dir: Path = Path("data/cache/nba"),
    base_dir: Path = Path("."),
    stats: list[str] | None = None,
    only_dates: set[str] | None = None,
    include_sgo: bool = True,
    include_odds_api: bool = True,
    allow_past_cache: bool = False,
    train_cutoff_date: str | None = None,
    max_history_gap_days: int = 45,
) -> int:
    """
    Evaluate props found in local JSON caches using LivePropEngine and upsert into SQLite.
    - Enforces strict causality: every prediction uses only games with GAME_DATE_DT < game_date.
    - Requires recent active-season history (player's last game within `max_history_gap_days` of game_date).
    - Blocks games already started unless `allow_past_cache=True` (for historical cache replay).
    """
    stats_set = set(stats or ALL_PROP_STATS)
    props = load_cached_props_from_disk(
        base_dir=base_dir,
        include_odds_api=include_odds_api,
        include_sgo=include_sgo,
        only_dates=only_dates,
    )
    props = [p for p in props if p.get("stat") in stats_set]
    if not allow_past_cache:
        before_n = len(props)
        props = [
            p for p in props
            if not is_game_already_started(p.get("commence_time"), p.get("game_date"))
        ]
        skipped_past = before_n - len(props)
        if skipped_past > 0:
            logger.info(f"Skipped {skipped_past} lines from games already started/past (use --allow-past-cache to replay)")

    if not props:
        logger.info("No eligible cached prop lines found in local disk caches.")
        return 0

    logger.info(f"Loaded {len(props)} real prop lines from local caches (0 API calls)")

    df_hist = load_local_historical_gamelogs(cache_dir=cache_dir)
    df_teams = load_local_team_metrics(cache_dir=cache_dir)
    if df_hist.empty:
        logger.warning("No local NBA gamelog parquets found in data/cache/nba")
        return 0

    # Verify dataset has up-to-date season coverage before logging
    latest_avail = pd.Timestamp(df_hist["GAME_DATE_DT"].max())
    min_prop_date = pd.Timestamp(min(p["game_date"] for p in props))
    if (min_prop_date - latest_avail).days > max_history_gap_days:
        logger.error(
            f"Aborting log: local gamelogs end at {latest_avail.date()}, which is "
            f"{(min_prop_date - latest_avail).days} days before {min_prop_date.date()}. "
            f"Refresh active-season gamelogs first."
        )
        return 0

    engine = LivePropEngine.load_or_train(
        season=season,
        df_teams=df_teams,
        cache_dir=cache_dir,
        save_dir=Path("models/saved"),
        stats=list(stats_set),
        train_cutoff_date=train_cutoff_date,
    )

    # Index player history by normalized name -> (player_id, player_hist)
    name_to_pid: dict[str, int] = {}
    for row in df_hist[["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates(subset=["PLAYER_ID"], keep="last").itertuples(index=False):
        name_to_pid[normalize_player_name(row.PLAYER_NAME)] = int(row.PLAYER_ID)

    hist_by_pid = {int(pid): grp for pid, grp in df_hist.groupby("PLAYER_ID", sort=False)}

    # Team abbreviation lookup
    full_to_abbr: dict[str, str] = {}
    try:
        from nba_api.stats.static import teams as nba_static_teams
        for t in nba_static_teams.get_teams():
            full_to_abbr[t["full_name"].lower()] = t["abbreviation"].upper()
    except Exception:
        pass

    records: list[dict] = []
    skipped_stale_player = 0
    for p in props:
        norm = normalize_player_name(p["player_name"])
        pid = name_to_pid.get(norm)
        if not pid:
            continue
        p_hist_full = hist_by_pid.get(pid)
        if p_hist_full is None or len(p_hist_full) < 5:
            continue

        # STRICT CAUSALITY: use ONLY games strictly before p['game_date']
        target_ts = pd.Timestamp(p["game_date"])
        p_hist = p_hist_full[p_hist_full["GAME_DATE_DT"] < target_ts]
        if len(p_hist) < 5:
            continue

        # Require recent active-season history (avoid predicting off stale prior-season data)
        last_game_ts = pd.Timestamp(p_hist["GAME_DATE_DT"].max())
        if (target_ts - last_game_ts).days > max_history_gap_days:
            skipped_stale_player += 1
            continue

        # Infer home/away and opponent from player's latest team vs home_team/away_team
        last_team_abbr = str(p_hist.iloc[-1].get("TEAM_ABBREVIATION") or str(p_hist.iloc[-1].get("MATCHUP", "")).split()[0]).upper()
        home_abbr = full_to_abbr.get(p["home_team"].lower(), "")
        away_abbr = full_to_abbr.get(p["away_team"].lower(), "")
        if last_team_abbr and last_team_abbr == home_abbr:
            is_home, opponent = True, away_abbr or p["away_team"]
        elif last_team_abbr and last_team_abbr == away_abbr:
            is_home, opponent = False, home_abbr or p["home_team"]
        else:
            is_home, opponent = True, away_abbr or p["away_team"]

        pred = engine.predict_prop(
            player_hist=p_hist,
            stat_col=p["stat"],
            line=float(p["line"]),
            is_home=is_home,
            opponent=opponent,
            target_date=target_ts,
        )

        ov_odds = float(p.get("over_odds") or 0.0)
        un_odds = float(p.get("under_odds") or 0.0)
        ev_o, stake_o = _ev_and_kelly(pred["prob_over"], ov_odds)
        ev_u, stake_u = _ev_and_kelly(pred["prob_under"], un_odds)

        if ov_odds > 1.01 and (un_odds <= 1.01 or ev_o >= ev_u):
            side, ev_pick, stake_pick, best_book = "OVER", ev_o, stake_o, p.get("over_book", "")
        elif un_odds > 1.01:
            side, ev_pick, stake_pick, best_book = "UNDER", ev_u, stake_u, p.get("under_book", "")
        else:
            side, ev_pick, stake_pick, best_book = "NONE", -999.0, 0.0, ""

        records.append(
            {
                "game_date": p["game_date"],
                "event_id": p.get("event_id", ""),
                "home_team": p.get("home_team", ""),
                "away_team": p.get("away_team", ""),
                "player_id": pid,
                "player_name": p["player_name"],
                "stat": p["stat"],
                "line": float(p["line"]),
                "over_odds": ov_odds if ov_odds > 1.01 else None,
                "under_odds": un_odds if un_odds > 1.01 else None,
                "best_book": best_book,
                "is_two_way": bool(p.get("is_two_way", False)),
                "novig_over": p.get("novig_over"),
                "provider": p.get("provider", "local_cache"),
                "model_version": pred["model_version"],
                "projected": pred["proj"],
                "prob_over": pred["prob_over"],
                "prob_under": pred["prob_under"],
                "recommended_side": side,
                "ev_pct": ev_pick,
                "kelly_stake": stake_pick,
            }
        )

    saved = upsert_predictions(records, db_path=db_path)
    logger.info(
        f"Upserted {saved} predictions into {db_path} (predicciones_reales) | "
        f"skipped stale-history players: {skipped_stale_player}"
    )
    return saved


def print_summary(
    db_path: str = DB_DEFAULT_PATH,
    model_version: str | None = None,
    only_main_lines: bool = False,
):
    label = "MAIN LINES ONLY (2-Way, 1.75-2.30)" if only_main_lines else "ALL GRADED LINES"
    perf = compute_live_performance(
        db_path=db_path,
        model_version=model_version,
        only_main_lines=only_main_lines,
    )
    s = perf["summary"]
    print("\n" + "=" * 65)
    print(f"LIVE TRACKING SUMMARY — {label}")
    print("=" * 65)
    print(f"Total: {s.get('n_total', 0)} | Calificadas: {s.get('n_graded', 0)} | Pendientes: {s.get('n_pending', 0)}")
    if s.get("n_graded", 0) > 0:
        print(
            f"MAE: {s['mae']:.2f} | RMSE: {s['rmse']:.2f} | Bias: {s['bias']:+.2f} | "
            f"ECE: {s['ece']:.4f} | Hit OVER: {s['hit_rate_over']*100:.1f}%"
        )
        print(
            f"Apuestas (+EV): {s['bet_n']} | Hit Rate: {s['bet_hit_rate']*100:.1f}% | "
            f"ROI Real: {s['roi_pct']:+.2f}% | Profit: {s['profit_1u']:+.2f}U"
        )
        if not perf["by_stat"].empty:
            print("\nPor Stat:")
            print(perf["by_stat"].to_string(index=False))
        if not perf["by_threshold"].empty:
            print("\nPor Umbral de Confianza (cuotas reales):")
            print(perf["by_threshold"].to_string(index=False))
    print("=" * 65)


def main():
    parser = argparse.ArgumentParser(description="Log and grade real NBA prop predictions (0 odds API calls)")
    parser.add_argument("--db", default=DB_DEFAULT_PATH, help="SQLite DB path")
    parser.add_argument("--season", default="2026-27", help="Active NBA season for live grading")
    parser.add_argument("--log", action="store_true", help="Log predictions from local JSON caches")
    parser.add_argument("--grade", action="store_true", help="Grade pending predictions via NBA gamelogs")
    parser.add_argument("--summary", action="store_true", help="Print performance summary")
    parser.add_argument("--no-nba-api", action="store_true", help="Grade offline using local parquets only")
    parser.add_argument("--allow-past-cache", action="store_true", help="Allow logging already-started cached games (replay)")
    parser.add_argument("--train-cutoff", default=None, help="Strict train cutoff YYYY-MM-DD (zero leakage replay)")
    parser.add_argument("--max-date", default=None, help="Only log cached games with game_date <= YYYY-MM-DD")
    args = parser.parse_args()

    if not (args.log or args.grade or args.summary):
        args.summary = True

    only_dates = None
    if args.max_date:
        all_p = load_cached_props_from_disk()
        only_dates = {p["game_date"] for p in all_p if p["game_date"] <= args.max_date}

    if args.log:
        log_from_local_caches(
            db_path=args.db,
            season=args.season,
            only_dates=only_dates,
            allow_past_cache=args.allow_past_cache,
            train_cutoff_date=args.train_cutoff,
        )
    if args.grade:
        res = grade_pending_predictions(
            db_path=args.db,
            season=None if args.no_nba_api else args.season,
            fetch_nba_api=not args.no_nba_api,
        )
        logger.info(res["message"])
    if args.summary:
        print_summary(db_path=args.db, only_main_lines=False)
        print_summary(db_path=args.db, only_main_lines=True)


if __name__ == "__main__":
    main()

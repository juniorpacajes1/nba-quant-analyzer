#!/usr/bin/env python
"""
Daily NBA Player Prop Pipeline.

Orchestrates:
1. Fetch odds from SportsGameOdds + The Odds API
2. Fetch injuries from ESPN
3. Load trained models (or train fresh)
4. Generate predictions for each prop line
5. Calculate edge, Kelly sizing, filter
6. Save picks to Supabase
7. Send Telegram alerts

Usage:
    python scripts/run_daily.py --date 2024-12-14
    python scripts/run_daily.py --date today
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.nba_client import NBAClient, APIConfig as NBAAPIConfig
from data.odds_client import (
    SportsGameOddsClient, TheOddsAPIClient, APIConfig as OddsAPIConfig
)
from data.injuries_client import InjuriesClient, InjuriesConfig
from models.projection_fast import FastProjectionModel
from models.betting import (
    BetConfig, evaluate_bet, filter_bets, BetRecommendation, get_bet_config
)
from models.factors import FactorCalibrator
from models.distribution import DistributionSelector
from models.correlation import estimate_correlation_matrix
from models.calibrator import ProbabilityCalibrator
from models.live_engine import LivePropEngine, ALL_PROP_STATS

# Supabase (optional)
try:
    from supabase import create_client, Client
    HAS_SUPABASE = True
except ImportError:
    HAS_SUPABASE = False
    Client = None

# Telegram (optional)
try:
    import requests
    HAS_TELEGRAM = True
except ImportError:
    HAS_TELEGRAM = False

logger = logging.getLogger(__name__)

# Configuration from environment - NO HARDCODED SECRETS
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")
SGO_API_KEY = os.getenv("SGO_API_KEY")
ODDS_API_KEY = os.getenv("ODDS_API_KEY")

# Default bet config
DEFAULT_BANKROLL = float(os.getenv("BANKROLL", "10000"))
DEFAULT_KELLY_MULT = float(os.getenv("KELLY_MULTIPLIER", "0.25"))
DEFAULT_MIN_EDGE = float(os.getenv("MIN_EDGE", "0.03"))


class DailyPipeline:
    """Main daily prediction pipeline."""

    def __init__(
        self,
        target_date: date,
        bankroll: float = DEFAULT_BANKROLL,
        kelly_mult: float = DEFAULT_KELLY_MULT,
        min_edge: float = DEFAULT_MIN_EDGE,
        max_bets: int = 10,
        retrain: bool = False,
    ):
        self.target_date = target_date
        self.target_datetime = pd.Timestamp(target_date)
        self.retrain = retrain

        # Bet config
        self.bet_config = BetConfig(
            bankroll=bankroll,
            kelly_multiplier=kelly_mult,
            min_edge=min_edge,
            max_bets_per_day=max_bets,
        )

        # Initialize clients
        self._init_clients()

        # Model cache
        self.engine: Optional[LivePropEngine] = None
        self.models: dict[str, FastProjectionModel] = {}
        self.factor_calibrator: Optional[FactorCalibrator] = None
        self.dist_selector: Optional[DistributionSelector] = None
        self.prob_calibrator: Optional[ProbabilityCalibrator] = None
        self.copula_models: dict[int, object] = {}

    def _init_clients(self):
        """Initialize API clients."""
        # NBA data client
        nba_config = NBAAPIConfig(
            cache_dir=Path("data/cache/nba"),
            enable_cache=True,
        )
        self.nba_client = NBAClient(nba_config)

        # Odds clients
        odds_config = OddsAPIConfig(
            cache_dir=Path("data/cache/odds"),
            cache_ttl_hours=2,  # Short TTL for daily odds
            enable_cache=True,
        )
        self.sgo_client = SportsGameOddsClient(SGO_API_KEY, odds_config) if SGO_API_KEY else None
        self.odds_client = TheOddsAPIClient(ODDS_API_KEY, odds_config) if ODDS_API_KEY else None

        # Injuries client
        injuries_config = InjuriesConfig(
            cache_dir=Path("data/cache/injuries"),
            cache_ttl_minutes=30,
            enable_cache=True,
        )
        self.injuries_client = InjuriesClient(injuries_config)

        # Supabase
        self.supabase: Optional[Client] = None
        if HAS_SUPABASE and SUPABASE_KEY:
            try:
                self.supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
                logger.info("Supabase connected")
            except Exception as e:
                logger.warning(f"Supabase connection failed: {e}")

    def run(self) -> list[BetRecommendation]:
        """Execute full daily pipeline."""
        logger.info(f"=== DAILY PIPELINE START: {self.target_date} ===")

        # 1. Load/prepare training data
        logger.info("Loading training data...")
        df_train, df_teams = self._load_training_data()

        # 2. Train or load models
        logger.info("Preparing models...")
        self._prepare_models(df_train, df_teams)

        # 3. Fetch today's odds
        logger.info("Fetching odds...")
        prop_lines = self._fetch_odds()
        if not prop_lines:
            logger.warning("No prop lines found for today")
            return []

        logger.info(f"Found {len(prop_lines)} prop lines")
        self._total_lines = len(prop_lines)

        # 4. Fetch injuries
        logger.info("Fetching injuries...")
        injuries = self.injuries_client.fetch()

        # 5. Generate predictions
        logger.info("Generating predictions...")
        recommendations = self._generate_predictions(prop_lines, df_train, df_teams, injuries)

        # 6. Filter bets
        logger.info("Filtering bets...")
        filtered = filter_bets(recommendations, self.bet_config)

        logger.info(f"Actionable bets: {len(filtered)} / {len(recommendations)}")

        # 7. Save to Supabase
        if self.supabase and filtered:
            self._save_to_supabase(filtered)

        # 8. Send Telegram alerts
        if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID and filtered:
            self._send_telegram_alerts(filtered)

        # 9. Print summary
        self._print_summary(filtered)

        logger.info("=== DAILY PIPELINE COMPLETE ===")
        return filtered

    def _load_training_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Load multi-season enriched training data and team metrics."""
        seasons = ["2022-23", "2023-24", "2024-25"]
        dfs = []
        for season in seasons:
            df = self.nba_client.get_all_gamelogs_enriched(season)
            if not df.empty:
                dfs.append(df)
        df_all = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        df_teams = self.nba_client.get_team_metrics("2024-25")

        # Filter to games strictly before target date (no data leakage)
        if not df_all.empty:
            date_col = "GAME_DATE_DT" if "GAME_DATE_DT" in df_all.columns else "GAME_DATE"
            df_all[date_col] = pd.to_datetime(df_all[date_col])
            df_train = df_all[df_all[date_col] < self.target_datetime].copy()
        else:
            df_train = pd.DataFrame()

        logger.info(f"Training data: {len(df_train)} enriched games from {seasons[0]}-{seasons[-1]}")
        logger.info(f"Team metrics: {len(df_teams)} teams")

        return df_train, df_teams

    def _prepare_models(self, df_train: pd.DataFrame, df_teams: pd.DataFrame):
        """Train or load unified LivePropEngine (Ridge + opponent defense + NegBin/Normal + Platt)."""
        stats = ALL_PROP_STATS
        self.engine = LivePropEngine.load_or_train(
            season="2024-25",
            df_teams=df_teams,
            df_current_logs=df_train,
            cache_dir=Path("data/cache/nba"),
            save_dir=Path("models/saved"),
            stats=stats,
            force_retrain=self.retrain,
        )
        self.models = self.engine.models
        self.factor_calibrator = self.engine.factor_calibrator
        self.prob_calibrator = self.engine.prob_calibrator
        self.dist_selector = DistributionSelector(min_samples=15, criterion="aic")
        logger.info(
            f"LivePropEngine ready ({self.engine.model_version}): "
            f"{len(self.models)} Ridge models, {len(self.prob_calibrator.calibrators)} Platt calibrators"
        )

    def _fetch_odds(self) -> list:
        """Fetch and aggregate prop lines from all sources."""
        all_lines = []

        if self.sgo_client:
            try:
                # SGO returns all events + props in one call
                response = self.sgo_client.fetch_games(force_refresh=True)
                for event in response.games:
                    lines = self.sgo_client.parse_player_props(event)
                    all_lines.extend(lines)
                logger.info(f"SGO: {len(all_lines)} lines")
            except Exception as e:
                logger.error(f"SGO fetch failed: {e}")

        if self.odds_client:
            try:
                # The Odds API: get games first, then props per game
                response = self.odds_client.fetch_games(force_refresh=True)
                for game in response.games:
                    event_id = game.get("id")
                    if not event_id:
                        continue
                    props = self.odds_client.fetch_player_props(
                        event_id,
                        markets=[
                            "player_points", "player_rebounds", "player_assists",
                            "player_threes", "player_points_rebounds_assists",
                            "player_points_rebounds", "player_points_assists",
                            "player_rebounds_assists"
                        ],
                        force_refresh=True,
                    )
                    # Parse props (need to implement parser)
                    pass
                logger.info(f"The Odds API: games fetched")
            except Exception as e:
                logger.error(f"The Odds API fetch failed: {e}")

        return all_lines

    def _generate_predictions(
        self,
        prop_lines: list,
        df_train: pd.DataFrame,
        df_teams: pd.DataFrame,
        injuries: dict
    ) -> list[BetRecommendation]:
        """Generate predictions for all prop lines."""
        recommendations = []

        # Group lines by player for efficiency
        from collections import defaultdict
        lines_by_player = defaultdict(list)
        for line in prop_lines:
            lines_by_player[line.get("player_name", "")].append(line)

        for player_name, lines in lines_by_player.items():
            # Find player in training data
            player_id = None
            for line in lines:
                player_id = line.get("player_id")
                if player_id:
                    break

            if not player_id:
                # Try to find by name
                matches = df_train[df_train["PLAYER_NAME"].str.contains(player_name, case=False, na=False)]
                if not matches.empty:
                    player_id = matches["PLAYER_ID"].iloc[0]

            if not player_id:
                logger.debug(f"Player not found in training data: {player_name}")
                continue

            player_hist = df_train[df_train["PLAYER_ID"] == player_id].copy()
            if len(player_hist) < 10:
                continue

            # Check injury status
            injury = self.injuries_client.get_player_injury(player_name)
            if injury and injury.probability_play < 0.3:
                logger.info(f"Skipping {player_name} - injury prob play: {injury.probability_play}")
                continue

            # Predict for each line
            for line in lines:
                try:
                    rec = self._predict_line(line, player_hist, df_teams, player_id, player_name)
                    if rec:
                        recommendations.append(rec)
                except Exception as e:
                    logger.debug(f"Prediction failed for {player_name} {line.get('stat')}: {e}")

        return recommendations

    def _predict_line(
        self,
        line: dict,
        player_hist: pd.DataFrame,
        df_teams: pd.DataFrame,
        player_id: int,
        player_name: str
    ) -> Optional[BetRecommendation]:
        """Predict single prop line."""
        stat = line.get("stat")
        line_val = line.get("line")
        over_odds = line.get("over_odds")
        under_odds = line.get("under_odds")
        book = line.get("book", "")

        if stat not in self.models or self.engine is None:
            return None

        # Predict using unified LivePropEngine (Ridge + opponent defense only + NegBin/Normal + Platt)
        is_home = line.get("is_home", True)
        opponent = line.get("opponent", "")
        pred_out = self.engine.predict_prop(
            player_hist=player_hist,
            stat_col=stat,
            line=float(line_val),
            is_home=bool(is_home),
            opponent=opponent,
            target_date=self.target_datetime,
        )
        projection = pred_out["proj"]
        prob_over = pred_out["prob_over"]
        prob_under = pred_out["prob_under"]

        # Evaluate bet
        from datetime import datetime, timezone
        rec = evaluate_bet(
            projection=projection,
            prob_over=prob_over,
            prob_under=prob_under,
            line=line_val,
            over_odds=over_odds,
            under_odds=under_odds,
            config=self.bet_config,
            player_name=player_name,
            stat=stat,
        )

        # Fill in metadata
        rec.game_id = line.get("game_id", "")
        rec.game_date = line.get("game_date", str(self.target_date))
        rec.home_team = line.get("home_team", "")
        rec.away_team = line.get("away_team", "")
        rec.player_id = player_id
        rec.book = book

        return rec

    def _save_to_supabase(self, recommendations: list[BetRecommendation]):
        """Save picks to Supabase."""
        try:
            table = "daily_picks"
            data = [r.to_dict() for r in recommendations]
            self.supabase.table(table).upsert(data).execute()
            logger.info(f"Saved {len(data)} picks to Supabase")
        except Exception as e:
            logger.error(f"Supabase save failed: {e}")

    def _send_telegram_alerts(self, recommendations: list[BetRecommendation]):
        """Send Telegram alerts for actionable bets."""
        try:
            for rec in recommendations:
                msg = self._format_telegram_message(rec)
                url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
                requests.post(url, json={
                    "chat_id": TELEGRAM_CHAT_ID,
                    "text": msg,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True
                }, timeout=10)
            logger.info(f"Sent {len(recommendations)} Telegram alerts")
        except Exception as e:
            logger.error(f"Telegram send failed: {e}")

    def _format_telegram_message(self, rec: BetRecommendation) -> str:
        """Format bet recommendation for Telegram."""
        side_emoji = "🔼" if rec.recommended_side == "OVER" else "🔽"
        stat_emoji = {"PTS": "🏀", "REB": "🛡", "AST": "🎯", "FG3M": "🎯"}.get(rec.stat, "📊")

        return (
            f"{side_emoji} <b>{rec.player_name}</b> {stat_emoji} {rec.stat} "
            f"{rec.recommended_side} {rec.line:.1f} @ {rec.over_odds if rec.recommended_side=='OVER' else rec.under_odds:+d}\n"
            f"   Proj: {rec.projection:.1f} | Edge: {rec.edge_over*100:.1f}% | "
            f"Kelly: {rec.kelly_over*100:.2f}% | Stake: ${rec.recommended_stake:.2f}\n"
            f"   Conf: {rec.confidence*100:.0f}% | Book: {rec.book}"
        )

    def _print_summary(self, recommendations: list[BetRecommendation]):
        """Print summary to console."""
        print(f"\n{'='*60}")
        print(f"DAILY PICKS - {self.target_date}")
        print(f"{'='*60}")
        print(f"Bankroll: ${self.bet_config.bankroll:,.0f} | Kelly: {self.bet_config.kelly_multiplier*100:.0f}% | Min Edge: {self.bet_config.min_edge*100:.1f}%")
        print(f"Total lines analyzed: {getattr(self, '_total_lines', 'N/A')}")
        print(f"Actionable bets: {len(recommendations)}")
        print(f"{'-'*60}")

        if not recommendations:
            print("No bets meeting criteria today.")
        else:
            total_stake = sum(r.recommended_stake for r in recommendations)
            for i, r in enumerate(recommendations, 1):
                print(f"{i}. {r.player_name} {r.stat} {r.recommended_side} {r.line:.1f} "
                      f"@ {r.over_odds if r.recommended_side=='OVER' else r.under_odds:+d}")
                print(f"   Proj: {r.projection:.1f} | Edge: {r.edge_over*100:.1f}% | "
                      f"Stake: ${r.recommended_stake:.2f} ({r.kelly_over*100:.2f}%) | Conf: {r.confidence*100:.0f}%")
            print(f"{'-'*60}")
            print(f"Total Stake: ${total_stake:.2f} ({total_stake/self.bet_config.bankroll*100:.2f}% bankroll)")
        print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Daily NBA Prop Pipeline")
    parser.add_argument("--date", default="today", help="Target date (YYYY-MM-DD or 'today')")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--kelly", type=float, default=DEFAULT_KELLY_MULT)
    parser.add_argument("--min-edge", type=float, default=DEFAULT_MIN_EDGE)
    parser.add_argument("--max-bets", type=int, default=10)
    parser.add_argument("--retrain", action="store_true", help="Force model retrain")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])

    args = parser.parse_args()

    # Parse date
    if args.date.lower() == "today":
        target_date = date.today()
    else:
        target_date = datetime.strptime(args.date, "%Y-%m-%d").date()

    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    # Run pipeline
    pipeline = DailyPipeline(
        target_date=target_date,
        bankroll=args.bankroll,
        kelly_mult=args.kelly,
        min_edge=args.min_edge,
        max_bets=args.max_bets,
        retrain=args.retrain,
    )

    try:
        pipeline.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
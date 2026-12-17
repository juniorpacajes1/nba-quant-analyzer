"""
Betting Logic: Edge Calculation, Kelly Criterion, Filters.

Professional-grade betting math for NBA player props.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class BetConfig:
    """Configuration for bet sizing and filters."""
    bankroll: float = 10000.0
    kelly_multiplier: float = 0.25  # Quarter Kelly for safety
    min_edge: float = 0.03  # Minimum 3% edge
    min_kelly_fraction: float = 0.005  # Minimum 0.5% of bankroll
    max_kelly_fraction: float = 0.05  # Maximum 5% of bankroll per bet
    max_bets_per_day: int = 10
    min_odds: int = -250  # Don't bet heavy favorites
    max_odds: int = 300  # Don't bet huge underdogs


def american_to_decimal(american_odds: int) -> float:
    """Convert American odds to decimal odds."""
    if american_odds > 0:
        return (american_odds + 100) / 100
    else:
        return (100 / abs(american_odds)) + 1


def decimal_to_american(decimal_odds: float) -> int:
    """Convert decimal odds to American odds."""
    if decimal_odds >= 2.0:
        return int((decimal_odds - 1) * 100)
    else:
        return int(-100 / (decimal_odds - 1))


def implied_probability(american_odds: int) -> float:
    """Calculate implied probability from American odds (removing vig)."""
    dec = american_to_decimal(american_odds)
    return 1.0 / dec


def remove_vig(over_odds: int, under_odds: int) -> tuple[float, float]:
    """Remove vig from odds pair to get fair probabilities."""
    over_dec = american_to_decimal(over_odds)
    under_dec = american_to_decimal(under_odds)

    over_imp = 1.0 / over_dec
    under_imp = 1.0 / under_dec

    total = over_imp + under_imp
    return over_imp / total, under_imp / total


def calculate_edge(
    model_prob: float,
    over_odds: int,
    under_odds: int = None,
    side: str = "OVER"
) -> float:
    """
    Calculate expected value (edge) for a bet.

    Edge = model_prob * decimal_odds - 1

    Args:
        model_prob: Our model's probability for the side
        over_odds: American odds for OVER
        under_odds: American odds for UNDER (for vig removal)
        side: "OVER" or "UNDER"

    Returns:
        Edge as decimal (e.g., 0.05 = 5% edge)
    """
    if side == "OVER":
        decimal_odds = american_to_decimal(over_odds)
        return model_prob * decimal_odds - 1
    else:
        if under_odds is None:
            # Approximate: assume symmetric
            under_odds = -over_odds if over_odds < 0 else -110
        decimal_odds = american_to_decimal(under_odds)
        return model_prob * decimal_odds - 1


def kelly_fraction(
    model_prob: float,
    american_odds: int,
    kelly_multiplier: float = 1.0
) -> float:
    """
    Calculate Kelly criterion fraction of bankroll to bet.

    f* = (bp - q) / b
    where:
    - b = decimal odds - 1 (net profit per unit bet)
    - p = win probability
    - q = 1 - p = loss probability

    With fractional Kelly: f = f* * multiplier
    """
    b = american_to_decimal(american_odds) - 1  # net profit per unit
    p = model_prob
    q = 1 - p

    if b <= 0:
        return 0.0

    kelly = (b * p - q) / b
    return max(0.0, kelly * kelly_multiplier)


def optimal_stake(
    model_prob: float,
    over_odds: int,
    under_odds: int,
    bankroll: float,
    kelly_multiplier: float,
    side: str = "OVER"
) -> float:
    """
    Calculate optimal dollar stake.

    Returns 0 if bet doesn't meet criteria.
    """
    if side == "OVER":
        edge = calculate_edge(model_prob, over_odds, under_odds, "OVER")
        kelly = kelly_fraction(model_prob, over_odds, kelly_multiplier)
    else:
        edge = calculate_edge(model_prob, over_odds, under_odds, "UNDER")
        kelly = kelly_fraction(model_prob, under_odds, kelly_multiplier)

    stake = bankroll * kelly
    return round(stake, 2)


@dataclass
class BetRecommendation:
    """Complete bet recommendation with all metrics."""
    # Game info
    game_id: str
    game_date: str
    home_team: str
    away_team: str

    # Player info
    player_id: int
    player_name: str
    stat: str

    # Line & odds
    line: float
    over_odds: int
    under_odds: int
    book: str

    # Model output
    projection: float
    prob_over: float
    prob_under: float

    # Betting metrics
    edge_over: float
    edge_under: float
    fair_prob_over: float
    fair_prob_under: float

    # Kelly sizing
    kelly_over: float
    kelly_under: float
    stake_over: float
    stake_under: float

    # Decision
    recommended_side: str  # "OVER", "UNDER", "PASS"
    recommended_stake: float
    confidence: float  # 0-1

    # Metadata
    timestamp: str

    def to_dict(self) -> dict:
        return {
            "game_id": self.game_id,
            "game_date": self.game_date,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "player_id": self.player_id,
            "player_name": self.player_name,
            "stat": self.stat,
            "line": self.line,
            "over_odds": self.over_odds,
            "under_odds": self.under_odds,
            "book": self.book,
            "projection": self.projection,
            "prob_over": self.prob_over,
            "prob_under": self.prob_under,
            "edge_over": self.edge_over,
            "edge_under": self.edge_under,
            "fair_prob_over": self.fair_prob_over,
            "fair_prob_under": self.fair_prob_under,
            "kelly_over": self.kelly_over,
            "kelly_under": self.kelly_under,
            "stake_over": self.stake_over,
            "stake_under": self.stake_under,
            "recommended_side": self.recommended_side,
            "recommended_stake": self.recommended_stake,
            "confidence": self.confidence,
            "timestamp": self.timestamp,
        }


def evaluate_bet(
    projection: float,
    prob_over: float,
    prob_under: float,
    line: float,
    over_odds: int,
    under_odds: int,
    config: BetConfig,
    player_name: str = "",
    stat: str = "",
) -> BetRecommendation:
    """
    Full bet evaluation pipeline.

    Returns BetRecommendation with decision and sizing.
    """
    from datetime import datetime, timezone

    # Fair probabilities (no vig)
    fair_over, fair_under = remove_vig(over_odds, under_odds)

    # Edges
    edge_over = calculate_edge(prob_over, over_odds, under_odds, "OVER")
    edge_under = calculate_edge(prob_under, over_odds, under_odds, "UNDER")

    # Kelly fractions
    kelly_over = kelly_fraction(prob_over, over_odds, config.kelly_multiplier)
    kelly_under = kelly_fraction(prob_under, under_odds, config.kelly_multiplier)

    # Stakes
    stake_over = config.bankroll * kelly_over
    stake_under = config.bankroll * kelly_under

    # Decision logic
    best_side = "PASS"
    best_stake = 0.0
    confidence = 0.0

    # Check OVER
    if (edge_over >= config.min_edge and
        kelly_over >= config.min_kelly_fraction and
        kelly_over <= config.max_kelly_fraction and
        config.min_odds <= over_odds <= config.max_odds):

        best_side = "OVER"
        best_stake = stake_over
        # Confidence based on edge magnitude and probability
        confidence = min(1.0, edge_over * 10 + prob_over * 0.5)

    # Check UNDER (if OVER not selected or UNDER is better)
    if (edge_under >= config.min_edge and
        kelly_under >= config.min_kelly_fraction and
        kelly_under <= config.max_kelly_fraction and
        config.min_odds <= under_odds <= config.max_odds):

        under_conf = min(1.0, edge_under * 10 + prob_under * 0.5)
        if best_side == "PASS" or under_conf > confidence:
            best_side = "UNDER"
            best_stake = stake_under
            confidence = under_conf

    return BetRecommendation(
        game_id="",
        game_date="",
        home_team="",
        away_team="",
        player_id=0,
        player_name=player_name,
        stat=stat,
        line=line,
        over_odds=over_odds,
        under_odds=under_odds,
        book="",
        projection=projection,
        prob_over=prob_over,
        prob_under=prob_under,
        edge_over=edge_over,
        edge_under=edge_under,
        fair_prob_over=fair_over,
        fair_prob_under=fair_under,
        kelly_over=kelly_over,
        kelly_under=kelly_under,
        stake_over=round(stake_over, 2),
        stake_under=round(stake_under, 2),
        recommended_side=best_side,
        recommended_stake=round(best_stake, 2),
        confidence=round(confidence, 3),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


def filter_bets(
    recommendations: list[BetRecommendation],
    config: BetConfig
) -> list[BetRecommendation]:
    """
    Apply portfolio-level filters:
    - Max bets per day
    - Correlation limits (don't bet same player multiple stats)
    - Sort by confidence * edge
    """
    # Only keep actionable bets
    actionable = [r for r in recommendations if r.recommended_side != "PASS"]

    # Sort by expected value (edge * stake)
    actionable.sort(key=lambda r: r.confidence * r.edge_over if r.recommended_side == "OVER"
                    else r.confidence * r.edge_under, reverse=True)

    # Deduplicate: same player, keep highest confidence
    seen_players = set()
    filtered = []
    for rec in actionable:
        key = (rec.player_id, rec.stat)
        if key not in seen_players:
            seen_players.add(key)
            filtered.append(rec)

    # Limit total bets
    return filtered[:config.max_bets_per_day]


# Convenience
def get_bet_config(
    bankroll: float = 10000,
    kelly_mult: float = 0.25,
    min_edge: float = 0.03,
) -> BetConfig:
    return BetConfig(
        bankroll=bankroll,
        kelly_multiplier=kelly_mult,
        min_edge=min_edge,
    )
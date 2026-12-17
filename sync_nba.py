import base64
import gzip
import io
import tomllib
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from nba_api.stats.endpoints import leaguedashteamstats, leaguegamelog

SEASON = "2026-27"
SECRETS_PATH = Path(".streamlit/secrets.toml")

with open(SECRETS_PATH, "rb") as f:
    secrets = tomllib.load(f)

SUPA_URL = str(secrets["SUPABASE_URL"]).strip().rstrip("/")
if SUPA_URL.endswith("/rest/v1"):
    SUPA_URL = SUPA_URL[:-8]
SUPA_KEY = str(secrets["SUPABASE_KEY"]).strip()

HEADERS = {
    "apikey": SUPA_KEY,
    "Content-Type": "application/json",
    "Prefer": "resolution=merge-duplicates,return=minimal",
}
if SUPA_KEY.startswith("eyJ"):
    HEADERS["Authorization"] = f"Bearer {SUPA_KEY}"

def upload_df(cache_key, df):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(df.to_csv(index=False).encode("utf-8"))
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    payload = {
        "cache_key": cache_key,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_b64": b64_str,
    }
    resp = requests.post(
        f"{SUPA_URL}/rest/v1/nba_cache",
        headers=HEADERS,
        params={"on_conflict": "cache_key"},
        json=payload,
        timeout=30,
    )
    if resp.status_code not in (200, 201, 204):
        raise RuntimeError(f"Error Supabase ({resp.status_code}): {resp.text}")
    print(f"OK -> {cache_key} subido ({len(df)} filas, {len(b64_str)//1024} KB)")

print(f"1/2 Descargando métricas de equipos ({SEASON})...")
adv = leaguedashteamstats.LeagueDashTeamStats(
    season=SEASON, measure_type_detailed_defense="Advanced", per_mode_detailed="PerGame", timeout=30
).get_data_frames()[0][["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]]

opp = leaguedashteamstats.LeagueDashTeamStats(
    season=SEASON, measure_type_detailed_defense="Opponent", per_mode_detailed="PerGame", timeout=30
).get_data_frames()[0][["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]

df_teams = adv.merge(opp, on="TEAM_ID")
df_teams["OPP_PRA"] = df_teams["OPP_PTS"] + df_teams["OPP_REB"] + df_teams["OPP_AST"]
df_teams["OPP_PR"] = df_teams["OPP_PTS"] + df_teams["OPP_REB"]
df_teams["OPP_PA"] = df_teams["OPP_PTS"] + df_teams["OPP_AST"]
df_teams["OPP_RA"] = df_teams["OPP_REB"] + df_teams["OPP_AST"]
upload_df(f"teams_{SEASON}", df_teams)

print(f"2/2 Descargando gamelogs de todos los jugadores ({SEASON})...")
df_logs = leaguegamelog.LeagueGameLog(
    season=SEASON, player_or_team_abbreviation="P", timeout=40
).get_data_frames()[0]
cols_keep = ["PLAYER_ID", "PLAYER_NAME", "GAME_ID", "GAME_DATE", "MATCHUP", "WL", "MIN", "PTS", "REB", "AST", "FG3M"]
df_logs = df_logs[[c for c in cols_keep if c in df_logs.columns]]
upload_df(f"gamelogs_{SEASON}", df_logs)

print("Sincronización completa. Ya puedes usar tu app web.")
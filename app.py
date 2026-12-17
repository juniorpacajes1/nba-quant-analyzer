import json
import math
import os
import pickle
import re
import sqlite3
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from html import escape as html_escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from nba_api.live.nba.endpoints import boxscore as live_boxscore, scoreboard
from nba_api.stats.endpoints import leaguedashteamstats, leaguegamelog, playergamelog
from nba_api.stats.static import players, teams

from backtesting.live_tracker import (
    _parse_bet_fields,
    can_delete_user_bet,
    compute_live_performance,
    get_cache_age_hours,
    grade_pending_predictions,
    grade_user_bets,
    init_live_predictions_table,
    is_game_already_started,
    migrate_apuestas_table,
    upsert_predictions,
    utc_to_nba_date,
)
from models.live_engine import (
    MODEL_VERSION as ML_MODEL_VERSION,
    LivePropEngine,
    compute_gamelogs_fingerprint,
    get_persistent_engine_path,
    load_local_historical_gamelogs,
)

# --- CONFIGURACIÓN GENERAL (100% LOCAL) ---
st.set_page_config(
    page_title="NBA Quant Analyzer v3.3 Pro (Local)",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    :root {
        --pc-bg: #0b0e14;
        --pc-card: #131822;
        --pc-elev: #182030;
        --pc-bd: rgba(148, 163, 184, 0.16);
        --pc-green: #22c55e;
        --pc-red: #ef4444;
        --pc-amber: #f59e0b;
        --pc-cyan: #38bdf8;
        --pc-text: #f1f5f9;
        --pc-muted: #94a3b8;
    }

    /* Superficie global props.cash y números tabulares */
    .stApp {
        background-color: var(--pc-bg);
    }
    section[data-testid="stSidebar"] {
        background-color: #0f141e;
        border-right: 1px solid var(--pc-bd);
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricDelta"],
    div[data-testid="stDataFrame"],
    .pc-num, .pc-pill-val, .pc-big-num, .pc-chip-val, .pc-score-num {
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.46rem;
        font-weight: 800;
        letter-spacing: -0.015em;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--pc-bd);
        border-radius: 13px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.34);
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--pc-bd) !important;
        border-radius: 14px !important;
        background-color: var(--pc-card);
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.24);
    }
    button[data-baseweb="tab"] {
        font-weight: 700 !important;
        letter-spacing: 0.01em;
    }

    /* Badges semánticos globales */
    .quant-badge-sgo {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(34, 197, 94, 0.12);
        color: #22c55e;
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.79rem;
        font-weight: 700;
        margin: 2px 0 8px 0;
    }
    .pc-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.03em;
        white-space: nowrap;
    }
    .pc-pill-green { background: rgba(34, 197, 94, 0.15); color: #22c55e; border: 1px solid rgba(34, 197, 94, 0.38); }
    .pc-pill-red   { background: rgba(239, 68, 68, 0.15); color: #ef4444; border: 1px solid rgba(239, 68, 68, 0.38); }
    .pc-pill-amber { background: rgba(245, 158, 11, 0.15); color: #f59e0b; border: 1px solid rgba(245, 158, 11, 0.38); }
    .pc-pill-cyan  { background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.38); }
    .pc-pill-slate { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.30); }

    /* Tarjetas elevadas props.cash reutilizables */
    .pc-hero-card {
        background: var(--pc-card);
        border: 1px solid var(--pc-bd);
        border-radius: 14px;
        padding: 18px 20px 16px 20px;
        margin: 8px 0 14px 0;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.36);
    }
    .pc-sub-grid {
        display: grid;
        gap: 10px;
    }
    .pc-cols-6 { grid-template-columns: repeat(6, minmax(0, 1fr)); }
    .pc-cols-5 { grid-template-columns: repeat(5, minmax(0, 1fr)); }
    .pc-cols-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
    .pc-cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    @media (max-width: 980px) {
        .pc-cols-6, .pc-cols-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
        .pc-cols-3 { grid-template-columns: 1fr; }
    }
    @media (max-width: 640px) {
        .pc-cols-6, .pc-cols-5, .pc-cols-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .pc-kpi-tile {
        background: var(--pc-elev);
        border: 1px solid var(--pc-bd);
        border-radius: 12px;
        padding: 10px 12px;
    }
    .pc-kpi-lbl {
        color: var(--pc-muted);
        font-size: 0.67rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .pc-kpi-val {
        color: var(--pc-text);
        font-size: 1.22rem;
        font-weight: 800;
        margin-top: 2px;
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }
    .pc-kpi-sub {
        color: var(--pc-muted);
        font-size: 0.72rem;
        margin-top: 2px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        font-variant-numeric: tabular-nums;
    }

    /* Barra de hit-rate y secuencia L15 (estilo props.cash) */
    .pc-trend-box {
        background: #0f1520;
        border: 1px solid var(--pc-bd);
        border-radius: 12px;
        padding: 12px 14px;
        margin: 12px 0;
    }
    .pc-hitbar-track {
        height: 9px;
        background: #0b0e14;
        border: 1px solid var(--pc-bd);
        border-radius: 999px;
        overflow: hidden;
        margin: 7px 0 10px 0;
    }
    .pc-hitbar-fill {
        height: 100%;
        border-radius: 999px;
    }
    .pc-streak-row {
        display: flex;
        align-items: center;
        gap: 5px;
        flex-wrap: wrap;
    }
    .pc-streak-chip {
        min-width: 28px;
        height: 24px;
        padding: 0 5px;
        border-radius: 6px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 0.74rem;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }
    .pc-mini-card {
        background: var(--pc-card);
        border: 1px solid var(--pc-bd);
        border-radius: 13px;
        padding: 13px 14px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
        display: flex;
        flex-direction: column;
        gap: 9px;
    }
    .pc-avatar-lg {
        width: 72px;
        height: 72px;
        border-radius: 14px;
        background: radial-gradient(circle at 50% 30%, #1f293d 0%, #0b0e14 85%);
        border: 1px solid var(--pc-bd);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .pc-avatar-lg img { width: 72px; height: 72px; object-fit: cover; object-position: top center; }
    .pc-avatar-sm {
        width: 46px;
        height: 46px;
        border-radius: 11px;
        background: radial-gradient(circle at 50% 30%, #1f293d 0%, #0b0e14 85%);
        border: 1px solid var(--pc-bd);
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .pc-avatar-sm img { width: 46px; height: 46px; object-fit: cover; object-position: top center; }
</style>
""", unsafe_allow_html=True)

def _load_dotenv_dict(env_path=".env"):
    """Lee pares KEY=VALUE desde .env local sin dependencias externas."""
    vals = {}
    p = Path(env_path)
    if not p.exists():
        return vals
    try:
        for raw_ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = raw_ln.strip()
            if not ln or ln.startswith("#") or "=" not in ln:
                continue
            k, v = ln.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                vals[k] = v
    except Exception:
        pass
    return vals


def _resolve_secret(var_name: str, dotenv_vals: dict) -> str:
    """Prioridad: .env local -> os.environ -> st.secrets (solo si no está vacío)."""
    v = str(dotenv_vals.get(var_name, "")).strip()
    if v:
        return v
    v = str(os.environ.get(var_name, "")).strip()
    if v:
        return v
    try:
        v = str(st.secrets.get(var_name, "")).strip()
        if v:
            return v
    except Exception:
        pass
    return ""


_DOTENV_VALS = _load_dotenv_dict(".env")
DEFAULT_PROPLINE_API_KEY = _resolve_secret("PROPLINE_API_KEY", _DOTENV_VALS)
DEFAULT_ODDS_API_KEY = _resolve_secret("ODDS_API_KEY", _DOTENV_VALS)
DEFAULT_SGO_API_KEY = _resolve_secret("SGO_API_KEY", _DOTENV_VALS)
DB_PATH = "apuestas_nba.db"
CACHE_PROPLINE_EVENTS_FILE = "cache_propline_events.json"
CACHE_ODDS_GAMES_FILE = "cache_odds_games.json"
CACHE_SGO_EVENTS_FILE = "cache_sgo_events.json"

PROPLINE_BASE_URL = "https://api.prop-line.com/v1/sports/basketball_nba"
ODDS_BASE_URL = "https://api.the-odds-api.com/v4/sports/basketball_nba"
SGO_EVENTS_URL = "https://api.sportsgameodds.com/v2/events"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"

MARKET_MAP = {
    "player_points": "PTS",
    "player_rebounds": "REB",
    "player_assists": "AST",
    "player_threes": "FG3M",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA"
}
REVERSE_MARKET_MAP = {v: k for k, v in MARKET_MAP.items()}

SGO_STAT_MAP = {
    "points": "PTS",
    "rebounds": "REB",
    "assists": "AST",
    "threePointersMade": "FG3M",
    "points+rebounds+assists": "PRA",
    "points+rebounds": "PR",
    "points+assists": "PA",
    "rebounds+assists": "RA"
}

# ==========================================================
# UTILIDADES DE TEXTO, TIEMPO Y CUOTAS
# ==========================================================
def normalize_name(name):
    """Elimina tildes, puntuación y sufijos (Jr., II, III) para cruces exactos."""
    if not name:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(name))
    no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    clean = re.sub(r"[^a-z0-9\s]", "", no_accents.lower())
    suffixes = {"jr", "sr", "ii", "iii", "iv", "v"}
    tokens = [t for t in clean.split() if t not in suffixes]
    return " ".join(tokens)

def parse_minutes(val):
    """Convierte minutos de nba_api ('34:15', '34', 34.0, None) a float seguro."""
    if pd.isna(val):
        return 0.0
    if isinstance(val, (int, float, np.number)):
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

def american_to_decimal(odds_val):
    """Convierte cuota americana ('-110', '+125') a decimal (1.909, 2.25)."""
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

def detectar_descanso(df_p):
    """Calcula días de descanso desde el último partido registrado."""
    if df_p.empty or "GAME_DATE_DT" not in df_p.columns:
        return None, False
    last_dt = df_p["GAME_DATE_DT"].dropna().max()
    if pd.isna(last_dt):
        return None, False
    hoy = pd.Timestamp(datetime.now().date())
    dias = int((hoy - last_dt.normalize()).days) - 1
    es_b2b = (dias == 0)
    return max(0, dias), es_b2b

# ==========================================================
# BASE DE DATOS LOCAL (SQLITE)
# ==========================================================
def init_db():
    migrate_apuestas_table(DB_PATH)
    init_live_predictions_table(DB_PATH)

def guardar_apuesta(
    tipo,
    seleccion,
    cuota,
    stake,
    game_date=None,
    commence_time_utc=None,
    player_id=None,
    player_name=None,
    team_home=None,
    team_away=None,
    market_type=None,
    stat=None,
    side=None,
    line=None,
    is_test=0,
):
    migrate_apuestas_table(DB_PATH)
    if not game_date and commence_time_utc:
        game_date = utc_to_nba_date(commence_time_utc)
    if not game_date:
        game_date = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")

    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    c.execute(
        """
        INSERT INTO apuestas (
            fecha, tipo, seleccion, cuota, stake, estado, ganancia_neta,
            game_date, commence_time_utc, player_id, player_name,
            team_home, team_away, market_type, stat, side, line, is_test
        ) VALUES (?, ?, ?, ?, ?, 'Pendiente', 0.0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            fecha,
            tipo,
            seleccion,
            float(cuota),
            float(stake),
            str(game_date) if game_date else None,
            str(commence_time_utc) if commence_time_utc else None,
            int(player_id) if player_id is not None and pd.notna(player_id) and int(player_id) > 0 else None,
            str(player_name) if player_name else None,
            str(team_home) if team_home else None,
            str(team_away) if team_away else None,
            str(market_type).upper() if market_type else None,
            str(stat).upper() if stat else None,
            str(side) if side else None,
            float(line) if line is not None and pd.notna(line) else None,
            int(bool(is_test)),
        ),
    )
    conn.commit()
    conn.close()

def actualizar_estado_apuesta(bet_id, nuevo_estado, cuota, stake):
    """
    Modo Auditoría: solo permite cierre manual de parlays pendientes no autocalificables.
    Cualquier apuesta estructurada (PROP/ML/SPREAD/TOTAL) o ya cerrada queda bloqueada.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM apuestas WHERE id = ?", (int(bet_id),)).fetchone()
    if not row:
        conn.close()
        return False, "Apuesta no encontrada."
    row_d = dict(row)
    mtype = str(row_d.get("market_type") or "").upper()
    estado_actual = str(row_d.get("estado") or "Pendiente")
    if estado_actual != "Pendiente":
        conn.close()
        return False, f"Bloqueado (Modo Auditoría): apuesta ya cerrada ({estado_actual})."
    if mtype in ("PROP", "ML", "SPREAD", "TOTAL"):
        conn.close()
        return False, "Bloqueado (Modo Auditoría): las apuestas estructuradas solo se califican automáticamente con nba_api."

    if nuevo_estado == "Ganada":
        ganancia = round(float(stake) * (float(cuota) - 1.0), 2)
    elif nuevo_estado == "Perdida":
        ganancia = round(-float(stake), 2)
    else:
        ganancia = 0.0
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "UPDATE apuestas SET estado = ?, ganancia_neta = ?, graded_source = 'manual_parlay', locked_at = ? WHERE id = ? AND estado = 'Pendiente'",
        (nuevo_estado, ganancia, now_str, int(bet_id)),
    )
    conn.commit()
    conn.close()
    return True, f"Parlay #{bet_id} actualizado a {nuevo_estado}."

def eliminar_apuesta(bet_id):
    """Modo Auditoría: elimina solo si es Pendiente antes del tip-off o fue creada como test."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    row = conn.execute("SELECT * FROM apuestas WHERE id = ?", (int(bet_id),)).fetchone()
    if not row:
        conn.close()
        return False, "Apuesta no encontrada."
    allowed, reason = can_delete_user_bet(dict(row))
    if not allowed:
        conn.close()
        return False, reason
    conn.execute("DELETE FROM apuestas WHERE id = ?", (int(bet_id),))
    conn.commit()
    conn.close()
    return True, f"Apuesta #{bet_id} eliminada ({reason})."

def cargar_apuestas():
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM apuestas ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# ==========================================================
# CACHÉ EN DISCO (0 CRÉDITOS AL REINICIAR)
# ==========================================================
def load_disk_cache(filepath):
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def save_disk_cache(filepath, data, remaining="N/A", markets=None):
    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "remaining": remaining,
        "markets": markets or [],
        "data": data
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)

# ==========================================================
# REPORTE DE LESIONES NBA EN VIVO (ESPN JSON GRATIS)
# ==========================================================
CACHE_INJURIES_FILE = "cache_injuries_espn.json"

def _parse_espn_injuries_payload(data):
    rows = []
    player_map = {}
    team_map = {}

    for team_block in data.get("injuries", []):
        team_name = team_block.get("displayName", "Desconocido")
        team_nick = team_name.split()[-1].lower()
        team_map.setdefault(team_nick, [])

        for inj in team_block.get("injuries", []):
            athlete = inj.get("athlete", {})
            p_name = athlete.get("displayName", "Desconocido")
            status = inj.get("status", "N/A")
            short_comment = inj.get("shortComment", "")
            detail = (inj.get("details") or {}).get("type", "") or short_comment
            if short_comment and detail and detail != short_comment:
                detail = f"{detail} — {short_comment}"

            entry = {
                "Equipo": team_name,
                "Jugador": p_name,
                "Estado": status,
                "Detalle": str(detail)[:140]
            }
            rows.append(entry)
            player_map[normalize_name(p_name)] = entry
            team_map[team_nick].append(entry)

    return pd.DataFrame(rows), player_map, team_map


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_espn_injuries_raw():
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "application/json",
    }
    resp = requests.get(ESPN_INJURIES_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    if not data.get("injuries"):
        raise ValueError("ESPN devolvió lista de lesiones vacía")
    save_disk_cache(CACHE_INJURIES_FILE, data, remaining="FREE", markets=["injuries"])
    return data, datetime.now().strftime("%Y-%m-%d %H:%M")


def get_nba_injuries(force_refresh=False):
    """
    Obtiene el reporte de lesiones NBA desde ESPN (gratis, caché local disk-first < 2h).
    No bloquea el arranque si hay caché fresco en disco y usa respaldo local si ESPN tiene timeout.
    """
    if force_refresh:
        _fetch_espn_injuries_raw.clear()
    else:
        inj_path = Path(CACHE_INJURIES_FILE)
        if inj_path.exists() and (time.time() - inj_path.stat().st_mtime) <= 7200.0:
            cached_fresh = load_disk_cache(CACHE_INJURIES_FILE)
            if cached_fresh and isinstance(cached_fresh.get("data"), dict):
                return _parse_espn_injuries_payload(cached_fresh["data"])
    try:
        data, _ = _fetch_espn_injuries_raw()
        return _parse_espn_injuries_payload(data)
    except Exception:
        cached = load_disk_cache(CACHE_INJURIES_FILE)
        if cached and isinstance(cached.get("data"), dict):
            return _parse_espn_injuries_payload(cached["data"])
        return pd.DataFrame(), {}, {}

def get_player_injury_badge(player_name, player_inj_map):
    norm_p = normalize_name(player_name)
    info = player_inj_map.get(norm_p)
    if not info:
        return "✅ Sano", None
    st_low = info["Estado"].lower()
    if "out" in st_low:
        return "🔴 Out", info
    elif "doubtful" in st_low:
        return "🟠 Doubtful", info
    else:
        return f"🟡 {info['Estado']}", info

def get_teammates_out(team_full_name, exclude_player, team_inj_map):
    if not team_full_name:
        return []
    nick = team_full_name.split()[-1].lower()
    inj_list = team_inj_map.get(nick, [])
    norm_ex = normalize_name(exclude_player)
    return [
        x for x in inj_list
        if normalize_name(x["Jugador"]) != norm_ex
        and ("out" in x["Estado"].lower() or "doubtful" in x["Estado"].lower())
    ]

# ==========================================================
# CONECTOR 1: SPORTSGAMEODDS v2 (SIN CUOTAS FALSAS DE RELLENO)
# ==========================================================
def fetch_sgo_events(api_key, force_refresh=False):
    if not force_refresh:
        cached = load_disk_cache(CACHE_SGO_EVENTS_FILE)
        if cached:
            return cached["data"], cached["remaining"], None, cached["updated_at"]

    ahora = datetime.now(timezone.utc)
    desde = ahora - timedelta(hours=4)
    hasta = ahora + timedelta(hours=40)

    params = {
        "leagueID": "NBA",
        "oddsAvailable": "true",
        "startsAfter": desde.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "startsBefore": hasta.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": 16
    }
    try:
        resp = requests.get(SGO_EVENTS_URL, params=params, headers={"X-Api-Key": api_key}, timeout=25)
    except Exception as e:
        return [], "N/A", str(e), None

    remaining = resp.headers.get("x-ratelimit-remaining", resp.headers.get("x-requests-remaining", "OK"))
    if resp.status_code != 200:
        return [], remaining, f"HTTP {resp.status_code} (SportsGameOdds): {resp.text[:300]}", None

    try:
        payload = resp.json()
    except Exception as e:
        return [], remaining, f"HTTP {resp.status_code} — Respuesta JSON inválida de SGO: {e}", None

    events = payload.get("data", []) if isinstance(payload, dict) else []
    if not events:
        msg_empty = payload.get("error") or payload.get("message") if isinstance(payload, dict) else ""
        detail = f" ({msg_empty})" if msg_empty else ""
        return [], remaining, f"HTTP 200 pero SportsGameOdds devolvió 0 eventos{detail}.", None

    save_disk_cache(CACHE_SGO_EVENTS_FILE, events, remaining, markets=["all"])
    return events, remaining, None, datetime.now().strftime("%Y-%m-%d %H:%M")

def pick_exact_market_line(entries):
    """
    Elige la línea exacta real (.0 o .5) más común (moda) entre las casas y
    selecciona la mejor cuota exclusivamente entre las casas que ofrecen ESA línea exacta.
    Evita promedios inexistentes (.2/.25) y evita mezclar la línea de una casa con la cuota de otra.
    """
    if not entries:
        return 0.0, 0.0, "N/A"
    # Normalizar a incrementos reales de 0.5
    norm = [(round(float(ln) * 2.0) / 2.0, float(od), str(bk)) for ln, od, bk in entries if od and float(od) > 1.01]
    if not norm:
        return 0.0, 0.0, "N/A"

    # Moda de líneas ofrecidas; en empate, la línea real más cercana a la mediana
    counts = {}
    for ln, _, _ in norm:
        counts[ln] = counts.get(ln, 0) + 1
    max_cnt = max(counts.values())
    med_raw = float(np.median([x[0] for x in norm]))
    top_lines = [ln for ln, c in counts.items() if c == max_cnt]
    chosen_line = min(top_lines, key=lambda ln: (abs(ln - med_raw), abs(ln)))

    same_line = [x for x in norm if x[0] == chosen_line]
    best = max(same_line, key=lambda x: x[1])
    return best[0], best[1], best[2]


def parse_sgo_game_odds(ev):
    teams_blk = ev.get("teams", {})
    home = teams_blk.get("home", {}).get("names", {}).get("long", "Local")
    away = teams_blk.get("away", {}).get("names", {}).get("long", "Visitante")

    res = {
        "id": ev.get("eventID", f"{away}_{home}"),
        "commence": ev.get("status", {}).get("startsAt", ""),
        "home": home,
        "away": away,
        "ml_home": 0.0,
        "ml_home_book": "N/A",
        "ml_away": 0.0,
        "ml_away_book": "N/A",
        "spread_home": 0.0,
        "spread_home_odds": 0.0,
        "spread_home_book": "N/A",
        "spread_away_odds": 0.0,
        "spread_away_book": "N/A",
        "total_line": 0.0,
        "total_over_odds": 0.0,
        "total_over_book": "N/A",
        "total_under_odds": 0.0,
        "total_under_book": "N/A",
        "books_count": 0,
        "provider": "SportsGameOdds",
        "_raw_sgo": ev
    }

    odds_dict = ev.get("odds", {})
    if not isinstance(odds_dict, dict):
        return res

    best_h, best_a = 0.0, 0.0
    spreads_home, spreads_away, totals_o, totals_u = [], [], [], []
    books_seen = set()

    for odd in odds_dict.values():
        if not isinstance(odd, dict) or odd.get("periodID") != "game":
            continue
        if odd.get("statID") != "points":
            continue
        entity = odd.get("statEntityID")
        bet_type = odd.get("betTypeID")
        side = odd.get("sideID")
        by_bm = odd.get("byBookmaker", {})

        entries = []
        if isinstance(by_bm, dict) and by_bm:
            for bm_k, bm_v in by_bm.items():
                if isinstance(bm_v, dict) and bm_v.get("available") is not False:
                    books_seen.add(bm_k)
                    entries.append((bm_k.replace("_", " ").title(), bm_v))
        else:
            if odd.get("bookOddsAvailable"):
                entries.append(("Consenso SGO", odd))

        if bet_type == "ml" and entity == "home" and side == "home":
            for bm_name, d in entries:
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if dec and dec > best_h:
                    best_h = dec
                    res["ml_home"] = dec
                    res["ml_home_book"] = bm_name

        elif bet_type == "ml" and entity == "away" and side == "away":
            for bm_name, d in entries:
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if dec and dec > best_a:
                    best_a = dec
                    res["ml_away"] = dec
                    res["ml_away_book"] = bm_name

        elif bet_type == "sp" and entity == "home" and side == "home":
            for bm_name, d in entries:
                sp = d.get("spread") or d.get("bookSpread") or odd.get("bookSpread") or odd.get("spread")
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if sp is not None and dec:
                    try:
                        spreads_home.append((float(sp), dec, bm_name))
                    except Exception:
                        pass

        elif bet_type == "sp" and entity == "away" and side == "away":
            for bm_name, d in entries:
                sp = d.get("spread") or d.get("bookSpread") or odd.get("bookSpread") or odd.get("spread")
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if sp is not None and dec:
                    try:
                        spreads_away.append((float(sp), dec, bm_name))
                    except Exception:
                        pass

        elif bet_type == "ou" and entity == "all" and side == "over":
            for bm_name, d in entries:
                ou = d.get("overUnder") or d.get("bookOverUnder") or odd.get("bookOverUnder") or odd.get("overUnder")
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if ou is not None and dec:
                    try:
                        totals_o.append((float(ou), dec, bm_name))
                    except Exception:
                        pass

        elif bet_type == "ou" and entity == "all" and side == "under":
            for bm_name, d in entries:
                ou = d.get("overUnder") or d.get("bookOverUnder") or odd.get("bookOverUnder") or odd.get("overUnder")
                dec = american_to_decimal(d.get("odds") or d.get("bookOdds"))
                if ou is not None and dec:
                    try:
                        totals_u.append((float(ou), dec, bm_name))
                    except Exception:
                        pass

    if spreads_home:
        sp_line, sp_odds, sp_book = pick_exact_market_line(spreads_home)
        res["spread_home"] = sp_line
        res["spread_home_odds"] = sp_odds
        res["spread_home_book"] = sp_book
        if spreads_away:
            same_sa = [
                (round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2])
                for x in spreads_away
                if round(float(x[0]) * 2.0) / 2.0 == round(-sp_line * 2.0) / 2.0
            ]
            if same_sa:
                best_sa = max(same_sa, key=lambda x: x[1])
                res["spread_away_odds"] = best_sa[1]
                res["spread_away_book"] = best_sa[2]
    if totals_o:
        ou_line, to_odds, to_book = pick_exact_market_line(totals_o)
        res["total_line"] = ou_line
        res["total_over_odds"] = to_odds
        res["total_over_book"] = to_book
        if totals_u:
            same_u = [(round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2]) for x in totals_u if round(float(x[0]) * 2.0) / 2.0 == ou_line]
            if same_u:
                best_tu = max(same_u, key=lambda x: x[1])
                res["total_under_odds"] = best_tu[1]
                res["total_under_book"] = best_tu[2]
    elif totals_u:
        ou_line, tu_odds, tu_book = pick_exact_market_line(totals_u)
        res["total_line"] = ou_line
        res["total_under_odds"] = tu_odds
        res["total_under_book"] = tu_book
    res["books_count"] = len(books_seen)
    return res

def parse_sgo_player_props(ev):
    """
    Extrae Player Props reales de SportsGameOdds SIN inventar cuotas faltantes.
    Marca claramente si la línea es 2-Way (Over y Under reales) o solo 1 lado.
    """
    players_dict = ev.get("players", {})
    odds_dict = ev.get("odds", {})
    if not isinstance(players_dict, dict) or not isinstance(odds_dict, dict):
        return []

    pid_to_name = {}
    for pid, pinfo in players_dict.items():
        if not isinstance(pinfo, dict):
            continue
        pname = pinfo.get("name") or f"{pinfo.get('firstName', '')} {pinfo.get('lastName', '')}".strip()
        if pname:
            pid_to_name[pid] = pname

    props_dict = {}
    for odd in odds_dict.values():
        if not isinstance(odd, dict):
            continue
        if odd.get("periodID") != "game" or odd.get("betTypeID") != "ou":
            continue

        stat_code = SGO_STAT_MAP.get(odd.get("statID"))
        if not stat_code:
            continue

        entity_id = odd.get("statEntityID")
        if entity_id not in pid_to_name:
            continue

        player_name = pid_to_name[entity_id]
        side = str(odd.get("sideID", "")).lower()
        if side not in ("over", "under"):
            continue

        by_bm = odd.get("byBookmaker", {})
        entries = []
        if isinstance(by_bm, dict) and by_bm:
            for bm_k, bm_v in by_bm.items():
                if isinstance(bm_v, dict) and bm_v.get("available") is not False:
                    line_val = bm_v.get("overUnder") or bm_v.get("bookOverUnder") or odd.get("bookOverUnder") or odd.get("overUnder")
                    dec = american_to_decimal(bm_v.get("odds"))
                    if line_val is not None and dec and dec > 1.01:
                        entries.append((bm_k.replace("_", " ").title(), float(line_val), dec))
        elif odd.get("bookOddsAvailable"):
            line_val = odd.get("bookOverUnder") or odd.get("overUnder")
            dec = american_to_decimal(odd.get("bookOdds"))
            if line_val is not None and dec and dec > 1.01:
                entries.append(("Consenso SGO", float(line_val), dec))

        for bm_title, line_f, dec_price in entries:
            key = (player_name, stat_code, line_f)
            if key not in props_dict:
                props_dict[key] = {
                    "player": player_name,
                    "stat": stat_code,
                    "line": line_f,
                    "over": 0.0,
                    "over_book": "N/A",
                    "under": 0.0,
                    "under_book": "N/A",
                    "over_prices": [],
                    "under_prices": [],
                    "books_over": set(),
                    "books_under": set()
                }
            if side == "over":
                props_dict[key]["over_prices"].append(dec_price)
                props_dict[key]["books_over"].add(bm_title)
                if dec_price > props_dict[key]["over"]:
                    props_dict[key]["over"] = dec_price
                    props_dict[key]["over_book"] = bm_title
            elif side == "under":
                props_dict[key]["under_prices"].append(dec_price)
                props_dict[key]["books_under"].add(bm_title)
                if dec_price > props_dict[key]["under"]:
                    props_dict[key]["under"] = dec_price
                    props_dict[key]["under_book"] = bm_title

    cleaned = []
    for item in props_dict.values():
        has_over = item["over"] > 1.01 and item["over_book"] != "N/A"
        has_under = item["under"] > 1.01 and item["under_book"] != "N/A"
        if not has_over and not has_under:
            continue

        item["is_two_way"] = bool(has_over and has_under)
        if item["is_two_way"]:
            avg_o = float(np.mean(item["over_prices"]))
            avg_u = float(np.mean(item["under_prices"]))
            imp_o, imp_u = 1.0 / avg_o, 1.0 / avg_u
            tot_imp = imp_o + imp_u
            item["novig_over"] = imp_o / tot_imp if tot_imp > 0 else 0.5
            item["novig_under"] = imp_u / tot_imp if tot_imp > 0 else 0.5
        else:
            item["novig_over"] = (1.0 / float(np.mean(item["over_prices"]))) if has_over else 0.0
            item["novig_under"] = (1.0 / float(np.mean(item["under_prices"]))) if has_under else 0.0

        item["books_seen"] = len(item["books_over"] | item["books_under"])
        del item["books_over"]
        del item["books_under"]
        cleaned.append(item)

    return sorted(cleaned, key=lambda x: (x["player"], x["stat"], x["line"]))

# ==========================================================
# CONECTOR 2: THE ODDS API v4 (SIN CUOTAS FALSAS DE RELLENO)
# ==========================================================
def fetch_odds_games(api_key, force_refresh=False):
    if not force_refresh:
        cached = load_disk_cache(CACHE_ODDS_GAMES_FILE)
        if cached:
            return cached["data"], cached["remaining"], None, cached["updated_at"]

    url = f"{ODDS_BASE_URL}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": "h2h,spreads,totals",
        "oddsFormat": "decimal"
    }
    try:
        resp = requests.get(url, params=params, timeout=20)
    except Exception as e:
        return [], "N/A", str(e), None

    remaining = resp.headers.get("x-requests-remaining", "N/A")
    if resp.status_code != 200:
        return [], remaining, f"HTTP {resp.status_code}: {resp.text[:250]}", None
    data = resp.json()
    save_disk_cache(CACHE_ODDS_GAMES_FILE, data, remaining, markets=["h2h", "spreads", "totals"])
    return data, remaining, None, datetime.now().strftime("%Y-%m-%d %H:%M")

def fetch_event_player_props(api_key, event_id, markets_list, force_refresh=False):
    cache_file = f"cache_props_{event_id}.json"
    cached = load_disk_cache(cache_file)

    if not force_refresh and cached:
        cached_markets = set(cached.get("markets", []))
        if set(markets_list).issubset(cached_markets):
            return cached["data"], cached["remaining"], None, True

    markets_to_fetch = (
        sorted(list(set(markets_list) | set(cached.get("markets", []))))
        if (cached and not force_refresh)
        else sorted(list(set(markets_list)))
    )

    url = f"{ODDS_BASE_URL}/events/{event_id}/odds"
    params = {
        "apiKey": api_key,
        "regions": "us",
        "markets": ",".join(markets_to_fetch),
        "oddsFormat": "decimal"
    }
    try:
        resp = requests.get(url, params=params, timeout=20)
    except Exception as e:
        return {}, "N/A", str(e), False

    remaining = resp.headers.get("x-requests-remaining", "N/A")
    if resp.status_code != 200:
        return {}, remaining, f"HTTP {resp.status_code}: {resp.text[:250]}", False
    data = resp.json()
    save_disk_cache(cache_file, data, remaining, markets=markets_to_fetch)
    return data, remaining, None, False

def parse_odds_game_odds(game):
    home = game["home_team"]
    away = game["away_team"]
    res = {
        "id": game["id"],
        "commence": game.get("commence_time", ""),
        "home": home,
        "away": away,
        "ml_home": 0.0,
        "ml_home_book": "N/A",
        "ml_away": 0.0,
        "ml_away_book": "N/A",
        "spread_home": 0.0,
        "spread_home_odds": 0.0,
        "spread_home_book": "N/A",
        "spread_away_odds": 0.0,
        "spread_away_book": "N/A",
        "total_line": 0.0,
        "total_over_odds": 0.0,
        "total_over_book": "N/A",
        "total_under_odds": 0.0,
        "total_under_book": "N/A",
        "books_count": len(game.get("bookmakers", [])),
        "provider": "The Odds API"
    }
    bookmakers = game.get("bookmakers", [])
    if not bookmakers:
        return res

    best_h, best_a = 0.0, 0.0
    spreads_home, spreads_away, totals_o, totals_u = [], [], [], []

    for bm in bookmakers:
        title = bm["title"]
        for m in bm.get("markets", []):
            if m["key"] == "h2h":
                for o in m.get("outcomes", []):
                    price = float(o["price"])
                    if o["name"] == home and price > best_h:
                        best_h = price
                        res["ml_home"] = price
                        res["ml_home_book"] = title
                    elif o["name"] == away and price > best_a:
                        best_a = price
                        res["ml_away"] = price
                        res["ml_away_book"] = title
            elif m["key"] == "spreads":
                for o in m.get("outcomes", []):
                    if o["name"] == home and "point" in o:
                        spreads_home.append((float(o["point"]), float(o["price"]), title))
                    elif o["name"] == away and "point" in o:
                        spreads_away.append((float(o["point"]), float(o["price"]), title))
            elif m["key"] == "totals":
                for o in m.get("outcomes", []):
                    if o["name"] == "Over" and "point" in o:
                        totals_o.append((float(o["point"]), float(o["price"]), title))
                    elif o["name"] == "Under" and "point" in o:
                        totals_u.append((float(o["point"]), float(o["price"]), title))

    if spreads_home:
        sp_line, sp_odds, sp_book = pick_exact_market_line(spreads_home)
        res["spread_home"] = sp_line
        res["spread_home_odds"] = sp_odds
        res["spread_home_book"] = sp_book
        if spreads_away:
            same_sa = [
                (round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2])
                for x in spreads_away
                if round(float(x[0]) * 2.0) / 2.0 == round(-sp_line * 2.0) / 2.0
            ]
            if same_sa:
                best_sa = max(same_sa, key=lambda x: x[1])
                res["spread_away_odds"] = best_sa[1]
                res["spread_away_book"] = best_sa[2]
    if totals_o:
        ou_line, to_odds, to_book = pick_exact_market_line(totals_o)
        res["total_line"] = ou_line
        res["total_over_odds"] = to_odds
        res["total_over_book"] = to_book
        if totals_u:
            same_u = [(round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2]) for x in totals_u if round(float(x[0]) * 2.0) / 2.0 == ou_line]
            if same_u:
                best_tu = max(same_u, key=lambda x: x[1])
                res["total_under_odds"] = best_tu[1]
                res["total_under_book"] = best_tu[2]
    elif totals_u:
        ou_line, tu_odds, tu_book = pick_exact_market_line(totals_u)
        res["total_line"] = ou_line
        res["total_under_odds"] = tu_odds
        res["total_under_book"] = tu_book
    return res

def parse_odds_player_props(event_data):
    bookmakers = event_data.get("bookmakers", [])
    if not bookmakers:
        return []

    props_dict = {}
    for bm in bookmakers:
        bm_title = bm["title"]
        for m in bm.get("markets", []):
            stat_code = MARKET_MAP.get(m["key"])
            if not stat_code:
                continue
            for o in m.get("outcomes", []):
                player_name = o.get("description")
                side = o.get("name")
                line = o.get("point")
                price = o.get("price")
                if not player_name or line is None or price is None:
                    continue
                p_val = float(price)
                if p_val <= 1.01:
                    continue
                key = (player_name, stat_code, float(line))
                if key not in props_dict:
                    props_dict[key] = {
                        "player": player_name,
                        "stat": stat_code,
                        "line": float(line),
                        "over": 0.0,
                        "over_book": "N/A",
                        "under": 0.0,
                        "under_book": "N/A",
                        "over_prices": [],
                        "under_prices": [],
                        "books_over": set(),
                        "books_under": set()
                    }
                if side == "Over":
                    props_dict[key]["over_prices"].append(p_val)
                    props_dict[key]["books_over"].add(bm_title)
                    if p_val > props_dict[key]["over"]:
                        props_dict[key]["over"] = p_val
                        props_dict[key]["over_book"] = bm_title
                elif side == "Under":
                    props_dict[key]["under_prices"].append(p_val)
                    props_dict[key]["books_under"].add(bm_title)
                    if p_val > props_dict[key]["under"]:
                        props_dict[key]["under"] = p_val
                        props_dict[key]["under_book"] = bm_title

    cleaned = []
    for item in props_dict.values():
        has_over = item["over"] > 1.01 and item["over_book"] != "N/A"
        has_under = item["under"] > 1.01 and item["under_book"] != "N/A"
        if not has_over and not has_under:
            continue

        item["is_two_way"] = bool(has_over and has_under)
        if item["is_two_way"]:
            avg_o = float(np.mean(item["over_prices"]))
            avg_u = float(np.mean(item["under_prices"]))
            imp_o, imp_u = 1.0 / avg_o, 1.0 / avg_u
            tot_imp = imp_o + imp_u
            item["novig_over"] = imp_o / tot_imp if tot_imp > 0 else 0.5
            item["novig_under"] = imp_u / tot_imp if tot_imp > 0 else 0.5
        else:
            item["novig_over"] = (1.0 / float(np.mean(item["over_prices"]))) if has_over else 0.0
            item["novig_under"] = (1.0 / float(np.mean(item["under_prices"]))) if has_under else 0.0

        item["books_seen"] = len(item["books_over"] | item["books_under"])
        del item["books_over"]
        del item["books_under"]
        cleaned.append(item)

    return sorted(cleaned, key=lambda x: (x["player"], x["stat"], x["line"]))


# ==========================================================
# CONECTOR 3: PROPLINE v1 (BULK CARTELERA + PROPS EN 1 LLAMADO)
# ==========================================================
PROPLINE_ALL_MARKETS = ["h2h", "spreads", "totals"] + list(MARKET_MAP.keys())


def _compact_propline_event(ev):
    compact_bms = []
    for bm in ev.get("bookmakers", []):
        compact_mkts = []
        for m in bm.get("markets", []):
            m_key = m.get("key")
            outcomes = []
            for o in m.get("outcomes", []):
                if o.get("price") is None:
                    continue
                if m_key in MARKET_MAP and (o.get("point") is None or o.get("name") not in ("Over", "Under")):
                    continue
                outcomes.append({
                    "name": o.get("name"),
                    "description": o.get("description"),
                    "price": o.get("price"),
                    "point": o.get("point"),
                    "side": o.get("side"),
                })
            if outcomes:
                compact_mkts.append({"key": m_key, "outcomes": outcomes})
        if compact_mkts:
            compact_bms.append({
                "key": bm.get("key", ""),
                "title": bm.get("title") or bm.get("key", ""),
                "markets": compact_mkts,
            })
    return {
        "id": str(ev.get("id", "")),
        "sport_key": ev.get("sport_key", "basketball_nba"),
        "home_team": ev.get("home_team", ""),
        "away_team": ev.get("away_team", ""),
        "commence_time": ev.get("commence_time", ""),
        "live": bool(ev.get("live", False)),
        "bookmakers": compact_bms,
    }


def fetch_propline_events(api_key, force_refresh=False):
    if not force_refresh:
        cached = load_disk_cache(CACHE_PROPLINE_EVENTS_FILE)
        if cached:
            return cached["data"], cached["remaining"], None, cached["updated_at"]

    url = f"{PROPLINE_BASE_URL}/odds"
    params = {"markets": ",".join(PROPLINE_ALL_MARKETS)}
    try:
        resp = requests.get(url, params=params, headers={"X-API-Key": api_key}, timeout=35)
    except Exception as e:
        return [], "N/A", str(e), None

    remaining = resp.headers.get("x-daily-remaining", resp.headers.get("x-ratelimit-remaining", "OK"))
    if resp.status_code != 200:
        return [], remaining, f"HTTP {resp.status_code} (PropLine): {resp.text[:300]}", None

    try:
        payload = resp.json()
    except Exception as e:
        return [], remaining, f"HTTP {resp.status_code} — Respuesta JSON inválida de PropLine: {e}", None

    raw_events = payload if isinstance(payload, list) else (payload.get("data", []) if isinstance(payload, dict) else [])
    non_outright = [ev for ev in raw_events if isinstance(ev, dict) and not ev.get("is_outright")]

    ahora = datetime.now(timezone.utc)
    desde = ahora - timedelta(hours=4)
    hasta = ahora + timedelta(hours=40)

    filtered = []
    for ev in non_outright:
        ct = ev.get("commence_time", "")
        try:
            dt = datetime.fromisoformat(str(ct).replace("Z", "+00:00"))
            if desde <= dt <= hasta:
                filtered.append(ev)
        except Exception:
            continue

    if not filtered:
        filtered = non_outright[:16]

    if not filtered:
        return [], remaining, "HTTP 200 pero PropLine devolvió 0 eventos NBA.", None

    events = [_compact_propline_event(ev) for ev in filtered]
    save_disk_cache(CACHE_PROPLINE_EVENTS_FILE, events, str(remaining), markets=PROPLINE_ALL_MARKETS)
    return events, str(remaining), None, datetime.now().strftime("%Y-%m-%d %H:%M")


def parse_propline_game_odds(ev):
    home = ev.get("home_team", "Local")
    away = ev.get("away_team", "Visitante")
    bookmakers = ev.get("bookmakers", [])
    res = {
        "id": str(ev.get("id", f"{away}_{home}")),
        "commence": ev.get("commence_time", ""),
        "home": home,
        "away": away,
        "ml_home": 0.0,
        "ml_home_book": "N/A",
        "ml_away": 0.0,
        "ml_away_book": "N/A",
        "spread_home": 0.0,
        "spread_home_odds": 0.0,
        "spread_home_book": "N/A",
        "spread_away_odds": 0.0,
        "spread_away_book": "N/A",
        "total_line": 0.0,
        "total_over_odds": 0.0,
        "total_over_book": "N/A",
        "total_under_odds": 0.0,
        "total_under_book": "N/A",
        "books_count": len(bookmakers),
        "provider": "PropLine",
        "_raw_propline": ev,
    }
    if not bookmakers:
        return res

    best_h, best_a = 0.0, 0.0
    spreads_home, spreads_away, totals_o, totals_u = [], [], [], []

    for bm in bookmakers:
        title = bm.get("title") or bm.get("key", "PropLine")
        for m in bm.get("markets", []):
            m_key = m.get("key")
            outcomes = m.get("outcomes", [])
            if m_key == "h2h":
                for o in outcomes:
                    dec = american_to_decimal(o.get("price"))
                    if not dec or dec <= 1.01:
                        continue
                    o_name = o.get("name")
                    o_side = o.get("side")
                    if (o_name == home or o_side == "home") and dec > best_h:
                        best_h = dec
                        res["ml_home"] = dec
                        res["ml_home_book"] = title
                    elif (o_name == away or o_side == "away") and dec > best_a:
                        best_a = dec
                        res["ml_away"] = dec
                        res["ml_away_book"] = title
            elif m_key == "spreads":
                bm_h, bm_a = [], []
                for o in outcomes:
                    pt = o.get("point")
                    dec = american_to_decimal(o.get("price"))
                    if pt is None or not dec or not (1.45 <= dec <= 2.60):
                        continue
                    o_name = o.get("name")
                    o_side = o.get("side")
                    if o_name == home or o_side == "home":
                        bm_h.append((float(pt), dec, title))
                    elif o_name == away or o_side == "away":
                        bm_a.append((float(pt), dec, title))
                if bm_h:
                    spreads_home.append(min(bm_h, key=lambda x: abs(x[1] - 1.91)))
                if bm_a:
                    spreads_away.append(min(bm_a, key=lambda x: abs(x[1] - 1.91)))
            elif m_key == "totals":
                bm_o, bm_u = [], []
                for o in outcomes:
                    pt = o.get("point")
                    dec = american_to_decimal(o.get("price"))
                    if pt is None or not dec or not (1.45 <= dec <= 2.60):
                        continue
                    if o.get("name") == "Over":
                        bm_o.append((float(pt), dec, title))
                    elif o.get("name") == "Under":
                        bm_u.append((float(pt), dec, title))
                if bm_o:
                    totals_o.append(min(bm_o, key=lambda x: abs(x[1] - 1.91)))
                if bm_u:
                    totals_u.append(min(bm_u, key=lambda x: abs(x[1] - 1.91)))

    if spreads_home:
        sp_line, sp_odds, sp_book = pick_exact_market_line(spreads_home)
        res["spread_home"] = sp_line
        res["spread_home_odds"] = sp_odds
        res["spread_home_book"] = sp_book
        if spreads_away:
            same_sa = [
                (round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2])
                for x in spreads_away
                if round(float(x[0]) * 2.0) / 2.0 == round(-sp_line * 2.0) / 2.0
            ]
            if same_sa:
                best_sa = max(same_sa, key=lambda x: x[1])
                res["spread_away_odds"] = best_sa[1]
                res["spread_away_book"] = best_sa[2]
    if totals_o:
        ou_line, to_odds, to_book = pick_exact_market_line(totals_o)
        res["total_line"] = ou_line
        res["total_over_odds"] = to_odds
        res["total_over_book"] = to_book
        if totals_u:
            same_u = [
                (round(float(x[0]) * 2.0) / 2.0, float(x[1]), x[2])
                for x in totals_u
                if round(float(x[0]) * 2.0) / 2.0 == ou_line
            ]
            if same_u:
                best_tu = max(same_u, key=lambda x: x[1])
                res["total_under_odds"] = best_tu[1]
                res["total_under_book"] = best_tu[2]
    elif totals_u:
        ou_line, tu_odds, tu_book = pick_exact_market_line(totals_u)
        res["total_line"] = ou_line
        res["total_under_odds"] = tu_odds
        res["total_under_book"] = tu_book
    return res


def parse_propline_player_props(ev):
    bookmakers = ev.get("bookmakers", [])
    if not bookmakers:
        return []

    props_dict = {}
    for bm in bookmakers:
        bm_title = bm.get("title") or bm.get("key", "PropLine")
        for m in bm.get("markets", []):
            stat_code = MARKET_MAP.get(m.get("key"))
            if not stat_code:
                continue
            for o in m.get("outcomes", []):
                player_name = o.get("description")
                side = o.get("name")
                line = o.get("point")
                price = o.get("price")
                if not player_name or line is None or price is None or side not in ("Over", "Under"):
                    continue
                player_name = re.sub(r"\s*\([A-Z]{2,4}\)\s*$", "", str(player_name)).strip()
                if not player_name:
                    continue
                p_val = american_to_decimal(price)
                if not p_val or p_val <= 1.01:
                    continue
                key = (player_name, stat_code, float(line))
                if key not in props_dict:
                    props_dict[key] = {
                        "player": player_name,
                        "stat": stat_code,
                        "line": float(line),
                        "over": 0.0,
                        "over_book": "N/A",
                        "under": 0.0,
                        "under_book": "N/A",
                        "over_prices": [],
                        "under_prices": [],
                        "books_over": set(),
                        "books_under": set(),
                    }
                if side == "Over":
                    props_dict[key]["over_prices"].append(p_val)
                    props_dict[key]["books_over"].add(bm_title)
                    if p_val > props_dict[key]["over"]:
                        props_dict[key]["over"] = p_val
                        props_dict[key]["over_book"] = bm_title
                elif side == "Under":
                    props_dict[key]["under_prices"].append(p_val)
                    props_dict[key]["books_under"].add(bm_title)
                    if p_val > props_dict[key]["under"]:
                        props_dict[key]["under"] = p_val
                        props_dict[key]["under_book"] = bm_title

    cleaned = []
    for item in props_dict.values():
        has_over = item["over"] > 1.01 and item["over_book"] != "N/A"
        has_under = item["under"] > 1.01 and item["under_book"] != "N/A"
        if not has_over and not has_under:
            continue

        item["is_two_way"] = bool(has_over and has_under)
        if item["is_two_way"]:
            avg_o = float(np.mean(item["over_prices"]))
            avg_u = float(np.mean(item["under_prices"]))
            imp_o, imp_u = 1.0 / avg_o, 1.0 / avg_u
            tot_imp = imp_o + imp_u
            item["novig_over"] = imp_o / tot_imp if tot_imp > 0 else 0.5
            item["novig_under"] = imp_u / tot_imp if tot_imp > 0 else 0.5
        else:
            item["novig_over"] = (1.0 / float(np.mean(item["over_prices"]))) if has_over else 0.0
            item["novig_under"] = (1.0 / float(np.mean(item["under_prices"]))) if has_under else 0.0

        item["books_seen"] = len(item["books_over"] | item["books_under"])
        del item["books_over"]
        del item["books_under"]
        cleaned.append(item)

    return sorted(cleaned, key=lambda x: (x["player"], x["stat"], x["line"]))

# ==========================================================
# FUNCIONES DE DATOS NBA (CON CARGA MASIVA ULTRA-RÁPIDA)
# ==========================================================
@st.cache_data(ttl=3600)
def get_all_players():
    active = players.get_active_players()
    full_map = {p["full_name"]: p["id"] for p in active}
    norm_map = {normalize_name(p["full_name"]): p["full_name"] for p in active}
    return full_map, norm_map

@st.cache_data(ttl=3600)
def get_team_maps():
    t_list = teams.get_teams()
    abbr_to_full = {t["abbreviation"]: t["full_name"] for t in t_list}
    full_to_abbr = {t["full_name"]: t["abbreviation"] for t in t_list}
    return abbr_to_full, full_to_abbr

@st.cache_data(ttl=3600)
def get_team_id_maps():
    t_list = teams.get_teams()
    abbr_to_id = {t["abbreviation"]: int(t["id"]) for t in t_list}
    full_to_id = {t["full_name"]: int(t["id"]) for t in t_list}
    return abbr_to_id, full_to_id

@st.cache_data(ttl=86400, show_spinner=False)
def get_player_positions(season):
    """Carga posiciones de jugadores NBA (1 sola consulta ligera con caché en disco)."""
    cache_path = Path("data/cache/nba") / f"player_positions_{season}.json"
    if cache_path.exists():
        try:
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            return {int(k): str(v) for k, v in raw.items() if v}
        except Exception:
            pass
    try:
        from nba_api.stats.endpoints import playerindex
        df_idx = playerindex.PlayerIndex(season=season, timeout=8).get_data_frames()[0]
        if not df_idx.empty and {"PERSON_ID", "POSITION"}.issubset(df_idx.columns):
            pos_map = {
                int(r["PERSON_ID"]): str(r["POSITION"]).strip()
                for _, r in df_idx[["PERSON_ID", "POSITION"]].dropna().iterrows()
                if str(r["POSITION"]).strip()
            }
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({str(k): v for k, v in pos_map.items()}), encoding="utf-8")
            return pos_map
    except Exception:
        pass
    return {}

@st.cache_data(ttl=3600, show_spinner=False)
def get_league_team_metrics(season, force_refresh: bool = False):
    """Carga métricas de equipos disk-first (<15ms desde parquet local); consulta NBA.com si falta o se fuerza."""
    cache_dir = Path("data/cache/nba")
    adv_p = cache_dir / f"team_stats_{season}_Advanced_PerGame.parquet"
    opp_p = cache_dir / f"team_stats_{season}_Opponent_PerGame.parquet"

    if not force_refresh and adv_p.exists() and opp_p.exists():
        try:
            adv = pd.read_parquet(adv_p)[["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]]
            opp = pd.read_parquet(opp_p)[["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]
            df = adv.merge(opp, on="TEAM_ID")
            df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
            df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
            df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
            df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]
            if not df.empty:
                return df
        except Exception:
            pass

    try:
        adv_raw = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Advanced", per_mode_detailed="PerGame", timeout=20
        ).get_data_frames()[0]
        opp_raw = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Opponent", per_mode_detailed="PerGame", timeout=20
        ).get_data_frames()[0]
        if not adv_raw.empty and not opp_raw.empty:
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                adv_raw.to_parquet(adv_p)
                opp_raw.to_parquet(opp_p)
            except Exception:
                pass
            adv = adv_raw[["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]]
            opp = opp_raw[["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]
            df = adv.merge(opp, on="TEAM_ID")
            df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
            df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
            df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
            df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]
            if not df.empty:
                return df
    except Exception:
        pass

    # Fallback final a disco si falló la red en force_refresh
    if adv_p.exists() and opp_p.exists():
        try:
            adv = pd.read_parquet(adv_p)[["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]]
            opp = pd.read_parquet(opp_p)[["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]
            df = adv.merge(opp, on="TEAM_ID")
            df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
            df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
            df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
            df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]
            return df
        except Exception:
            pass
    return pd.DataFrame()

@st.cache_data(ttl=1800, show_spinner=False)
def get_all_season_player_gamelogs(season, force_refresh: bool = False):
    """Carga gamelogs de jugadores disk-first (<20ms desde parquet local); descarga de NBA.com si falta o se fuerza."""
    pq_path = Path("data/cache/nba") / f"gamelog_{season}_P.parquet"
    df = pd.DataFrame()
    if not force_refresh and pq_path.exists():
        try:
            df = pd.read_parquet(pq_path)
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        try:
            lg = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation="P",
                timeout=30
            )
            df = lg.get_data_frames()[0]
            if not df.empty:
                try:
                    pq_path.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(pq_path)
                except Exception:
                    pass
        except Exception:
            df = pd.DataFrame()

    if df.empty and pq_path.exists():
        try:
            df = pd.read_parquet(pq_path)
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["MIN_NUM"] = df["MIN"].apply(parse_minutes)
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    df["PR"] = df["PTS"] + df["REB"]
    df["PA"] = df["PTS"] + df["AST"]
    df["RA"] = df["REB"] + df["AST"]
    df["LOC"] = df["MATCHUP"].apply(lambda x: "Local" if "vs." in str(x) else "Visitante")
    df["OPP_ABBR"] = df["MATCHUP"].apply(lambda x: str(x).split()[-1])
    df = df.sort_values(by="GAME_DATE_DT", ascending=False).reset_index(drop=True)
    return df

@st.cache_data(ttl=1800)
def get_player_gamelog(player_id, season):
    df_bulk = get_all_season_player_gamelogs(season)
    if not df_bulk.empty and "PLAYER_ID" in df_bulk.columns:
        sub = df_bulk[df_bulk["PLAYER_ID"] == player_id].copy()
        if not sub.empty:
            return sub.reset_index(drop=True)

    try:
        gamelog = playergamelog.PlayerGameLog(player_id=player_id, season=season, timeout=30)
        df = gamelog.get_data_frames()[0]
        if df.empty:
            return df
        df["MIN_NUM"] = df["MIN"].apply(parse_minutes)
        df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
        df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
        df["PR"] = df["PTS"] + df["REB"]
        df["PA"] = df["PTS"] + df["AST"]
        df["RA"] = df["REB"] + df["AST"]
        df["LOC"] = df["MATCHUP"].apply(lambda x: "Local" if "vs." in str(x) else "Visitante")
        df["OPP_ABBR"] = df["MATCHUP"].apply(lambda x: str(x).split()[-1])
        df = df.sort_values(by="GAME_DATE_DT", ascending=False).reset_index(drop=True)
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=300)
def get_today_games():
    try:
        board = scoreboard.ScoreBoard()
        return board.games.get_dict()
    except Exception:
        return []


def _parse_iso_clock_minutes(iso_val):
    """Convierte formato ISO-8601 de NBA live ('PT07M01.00S') a (minutos_float, '07:01')."""
    if not iso_val:
        return 0.0, "0:00"
    m = re.match(r"^PT(?:(\d+)M)?([0-9]+(?:\.[0-9]+)?)?S?$", str(iso_val).strip())
    if not m:
        return 0.0, "0:00"
    mins = int(m.group(1) or 0)
    secs = float(m.group(2) or 0.0)
    return mins + secs / 60.0, f"{mins}:{int(secs):02d}"


@st.cache_data(ttl=35, show_spinner=False)
def fetch_live_nba_scoreboard():
    """
    Obtiene el marcador oficial en vivo de NBA.com (cdn.nba.com, 0 créditos API).
    Caché corto de 35s para no saturar la NBA ni bloquear Streamlit.
    """
    try:
        board = scoreboard.ScoreBoard(timeout=10)
        games = board.games.get_dict() or []
        now_bo = (datetime.now(timezone.utc) - timedelta(hours=4)).strftime("%H:%M:%S")
        return games, now_bo, None
    except Exception as e:
        return [], None, f"NBA Live ScoreBoard no disponible momentáneamente ({type(e).__name__})."


@st.cache_data(ttl=35, show_spinner=False)
def fetch_live_nba_boxscore(game_id: str):
    """
    Obtiene el boxscore en vivo de un partido específico (nba_api.live BoxScore, 0 créditos).
    Solo se llama para game_ids con apuestas pendientes de hoy.
    """
    try:
        bs = live_boxscore.BoxScore(game_id=str(game_id), timeout=10)
        return bs.game.get_dict() or {}, None
    except Exception as e:
        return {}, f"BoxScore en vivo no disponible para {game_id} ({type(e).__name__})."


def filter_today_pending_bets(df_bets):
    """Filtra apuestas Pendiente correspondientes a la jornada de hoy en hora Bolivia (UTC-4)."""
    if df_bets is None or df_bets.empty:
        return pd.DataFrame()
    pend = df_bets[df_bets["estado"] == "Pendiente"].copy()
    if pend.empty:
        return pend

    now_bo = datetime.now(timezone.utc) - timedelta(hours=4)
    today_cal_bo = now_bo.strftime("%Y-%m-%d")
    # Corte de madrugada a las 04:00 BO para mantener activa la jornada nocturna NBA en curso
    today_slate_bo = (now_bo - timedelta(hours=4)).strftime("%Y-%m-%d")
    valid_dates = {today_cal_bo, today_slate_bo}

    def _bet_is_today(row):
        gd = str(row.get("game_date") or "").strip()[:10]
        if gd and gd in valid_dates:
            return True
        if not gd:
            f_dt = str(row.get("fecha") or "").strip()[:10]
            if f_dt in valid_dates:
                return True
        return False

    mask = pend.apply(_bet_is_today, axis=1)
    return pend[mask].reset_index(drop=True)


def _match_live_game_for_bet(parsed, live_games):
    """Encuentra el partido en vivo de NBA.com que corresponde a una apuesta pendiente."""
    if not live_games:
        return None
    t_h = normalize_name(parsed.get("team_home", ""))
    t_a = normalize_name(parsed.get("team_away", ""))
    side_n = normalize_name(parsed.get("side", ""))
    candidates = [x for x in (t_h, t_a, side_n) if x and x not in ("over", "under", "nan")]

    for g in live_games:
        ht = g.get("homeTeam", {})
        at = g.get("awayTeam", {})
        h_keys = {
            normalize_name(f"{ht.get('teamCity', '')} {ht.get('teamName', '')}"),
            normalize_name(ht.get("teamName", "")),
            normalize_name(ht.get("teamTricode", "")),
        }
        a_keys = {
            normalize_name(f"{at.get('teamCity', '')} {at.get('teamName', '')}"),
            normalize_name(at.get("teamName", "")),
            normalize_name(at.get("teamTricode", "")),
        }
        all_g_keys = (h_keys | a_keys) - {""}
        for cand in candidates:
            if cand in all_g_keys or any((k in cand or cand in k) for k in all_g_keys if len(k) >= 4):
                return g
    return None


def _compute_live_game_fraction(game_obj):
    """Fracción transcurrida del partido (0.05..1.0) para evaluar ritmo en vivo."""
    status = int(game_obj.get("gameStatus", 1) or 1)
    if status == 1:
        return 0.0
    if status == 3:
        return 1.0
    period = int(game_obj.get("period", 1) or 1)
    if period > 4:
        return 1.0
    clock_min, _ = _parse_iso_clock_minutes(game_obj.get("gameClock", ""))
    elapsed = (period - 1) * 12.0 + max(0.0, 12.0 - clock_min)
    return min(1.0, max(0.05, elapsed / 48.0))


def build_live_bets_snapshot(df_pending_today):
    """
    Construye el tablero de Seguimiento en Vivo para las apuestas pendientes de hoy.
    Usa únicamente `nba_api.live` (ScoreBoard + BoxScore solo para partidos relevantes).
    Retorna: (lista_filas, hay_activos, hay_finalizados, hora_actualizacion, error_msg)
    """
    if df_pending_today is None or df_pending_today.empty:
        return [], False, False, None, None

    live_games, updated_str, sb_err = fetch_live_nba_scoreboard()
    if sb_err:
        return [], False, False, updated_str, sb_err

    # Emparejar cada apuesta con su partido live y detectar qué boxscores hace falta pedir
    bet_items = []
    game_ids_needed = set()
    for _, row in df_pending_today.iterrows():
        rd = row.to_dict()
        parsed = _parse_bet_fields(rd)
        g_match = _match_live_game_for_bet(parsed, live_games)
        bet_items.append((rd, parsed, g_match))
        if g_match and int(g_match.get("gameStatus", 1) or 1) in (2, 3):
            if parsed.get("market_type") == "PROP" or not g_match:
                game_ids_needed.add(str(g_match.get("gameId")))

    # Si algún PROP no tenía team_home/team_away guardado, consultar los boxscores activos/finalizados para buscar por player_id
    unmatched_props = [x for x in bet_items if x[2] is None and x[1].get("market_type") == "PROP"]
    if unmatched_props:
        for g in live_games:
            if int(g.get("gameStatus", 1) or 1) in (2, 3):
                game_ids_needed.add(str(g.get("gameId")))

    box_cache = {}
    box_warnings = []
    for gid in sorted(game_ids_needed):
        b_data, b_err = fetch_live_nba_boxscore(gid)
        if b_err:
            box_warnings.append(b_err)
        elif b_data:
            box_cache[gid] = b_data

    # Mapa rápido de jugadores en vivo por personId y nombre normalizado
    live_player_by_id = {}
    live_player_by_name = {}
    for gid, b_data in box_cache.items():
        for side_k in ("homeTeam", "awayTeam"):
            t_blk = b_data.get(side_k, {}) or {}
            for pl in t_blk.get("players", []) or []:
                pid_l = int(pl.get("personId", 0) or 0)
                pname_l = str(pl.get("name", "")).strip()
                entry = {"player": pl, "game": b_data, "team_tri": t_blk.get("teamTricode", "")}
                if pid_l > 0:
                    live_player_by_id[pid_l] = entry
                if pname_l:
                    live_player_by_name[normalize_name(pname_l)] = entry

    rows_out = []
    has_active = False
    has_final = False

    for rd, parsed, g_match in bet_items:
        mtype = str(parsed.get("market_type") or "").upper()
        pid = int(parsed.get("player_id") or 0)
        p_name = str(parsed.get("player_name") or "").strip()
        if p_name.lower() == "nan":
            p_name = ""
        stat = str(parsed.get("stat") or "").upper()
        if stat == "NAN":
            stat = ""
        side = str(parsed.get("side") or "").strip()
        line = parsed.get("line")

        # Si el partido no matcheó por equipo, buscar por jugador en boxscores live
        p_entry = None
        if mtype == "PROP":
            if pid > 0 and pid in live_player_by_id:
                p_entry = live_player_by_id[pid]
            elif p_name and normalize_name(p_name) in live_player_by_name:
                p_entry = live_player_by_name[normalize_name(p_name)]
            if g_match is None and p_entry is not None:
                g_match = p_entry["game"]

        if g_match is None:
            st_val = float(rd["stake"])
            cu_val = float(rd["cuota"])
            rows_out.append({
                "id": int(rd["id"]),
                "game_id": "unmatched",
                "home_tri": "LOC",
                "away_tri": "VIS",
                "home_score": 0,
                "away_score": 0,
                "home_team_id": 0,
                "away_team_id": 0,
                "status_code": 0,
                "status_txt": "Sin datos",
                "market_type": mtype,
                "player_id": pid,
                "pick_team_id": 0,
                "partido": f"{parsed.get('team_away') or '?'} @ {parsed.get('team_home') or '?'}",
                "marcador": "—",
                "reloj": "Sin marcador live hoy",
                "estado_partido": "Sin datos",
                "entidad": p_name or side or rd["seleccion"],
                "mercado": f"{side} {line} {stat}".strip() if mtype == "PROP" else rd["seleccion"],
                "valor_vivo": "—",
                "big_cur": "—",
                "big_target": f"{line:.1f}" if line is not None else "",
                "bar_fill_pct": 0.0,
                "bar_marker_pct": 80.0,
                "bar_sub_txt": "Esperando NBA.com",
                "min_chip": "—",
                "pace_chip": "—",
                "margen_chip": "—",
                "margen_txt": "Esperando NBA.com",
                "semaforo": "⚪ PENDIENTE",
                "oncourt": False,
                "cuota": cu_val,
                "stake": st_val,
                "retorno": round(st_val * cu_val, 2),
            })
            continue

        # Usar datos más frescos del boxscore si está disponible
        gid_m = str(g_match.get("gameId", ""))
        g_live = box_cache.get(gid_m, g_match)
        ht = g_live.get("homeTeam", {}) or {}
        at = g_live.get("awayTeam", {}) or {}
        h_tri = str(ht.get("teamTricode", "LOC"))
        a_tri = str(at.get("teamTricode", "VIS"))
        h_tid = int(ht.get("teamId", 0) or 0)
        a_tid = int(at.get("teamId", 0) or 0)
        h_sc = int(ht.get("score", 0) or 0)
        a_sc = int(at.get("score", 0) or 0)
        status_code = int(g_live.get("gameStatus", 1) or 1)
        status_txt = str(g_live.get("gameStatusText", "")).strip()

        if status_code == 2:
            has_active = True
            estado_partido = "En juego"
            reloj_disp = f"🔴 En juego · {status_txt or 'Live'}"
        elif status_code == 3:
            has_final = True
            estado_partido = "Finalizado"
            reloj_disp = f"🏁 Finalizado ({status_txt or 'Final'})"
        else:
            estado_partido = "Por iniciar"
            reloj_disp = f"🕒 Por iniciar · {status_txt or 'Hoy'}"

        marcador_disp = f"{h_tri} {h_sc} - {a_sc} {a_tri}" if status_code in (2, 3) else f"{a_tri} @ {h_tri}"
        frac = _compute_live_game_fraction(g_live)

        valor_vivo = "—"
        margen_txt = "Por iniciar"
        semaforo = "⚪ POR INICIAR"
        oncourt = False
        big_cur = "0"
        big_target = f"{line:.1f}" if line is not None else ""
        bar_fill_pct = 0.0
        bar_marker_pct = 80.0
        bar_sub_txt = "Por iniciar"
        min_chip = "0 min"
        pace_chip = "—"
        margen_chip = "—"
        pick_team_id = h_tid

        if mtype == "PROP" and line is not None and stat:
            lado_u = side.upper()
            entidad_disp = p_name or rd["seleccion"]
            mercado_disp = f"{lado_u} {line:.1f} {stat}"
            big_target = f"{line:.1f}"
            bar_marker_pct = 80.0

            if status_code == 1:
                valor_vivo = f"0 {stat} (0 min)"
                big_cur = "0"
                bar_fill_pct = 0.0
                bar_sub_txt = f"0% hacia línea {line:.1f}"
                min_chip = "0 min"
                pace_chip = "—"
                margen_chip = f"{line:.1f}"
                margen_txt = f"Línea {line:.1f}"
                semaforo = "⚪ POR INICIAR"
            elif p_entry is None:
                valor_vivo = f"0 {stat} (0 min)"
                big_cur = "0"
                bar_fill_pct = 0.0
                min_chip = "0 min"
                pace_chip = "0.0"
                margen_chip = f"+{line:.1f}" if lado_u == "UNDER" else f"-{line:.1f}"
                if status_code == 3:
                    bar_sub_txt = "DNP (0 min jugados)"
                    margen_txt = "DNP (0 min)"
                    semaforo = "⚪ PUSH / DNP"
                else:
                    bar_sub_txt = "Sin minutos en pista aún"
                    margen_txt = "Sin minutos aún"
                    semaforo = "🟡 EN BANCA"
            else:
                pl = p_entry["player"]
                st_d = pl.get("statistics", {}) or {}
                oncourt = str(pl.get("oncourt", "0")) == "1" and status_code == 2
                played = str(pl.get("played", "0")) == "1"
                min_f, min_str = _parse_iso_clock_minutes(st_d.get("minutes", ""))
                if p_entry.get("team_tri") == a_tri:
                    pick_team_id = a_tid

                pts_v = int(st_d.get("points", 0) or 0)
                reb_v = int(st_d.get("reboundsTotal", 0) or 0)
                ast_v = int(st_d.get("assists", 0) or 0)
                fg3_v = int(st_d.get("threePointersMade", 0) or 0)
                stat_vals = {
                    "PTS": pts_v,
                    "REB": reb_v,
                    "AST": ast_v,
                    "FG3M": fg3_v,
                    "PRA": pts_v + reb_v + ast_v,
                    "PR": pts_v + reb_v,
                    "PA": pts_v + ast_v,
                    "RA": reb_v + ast_v,
                }
                cur_val = float(stat_vals.get(stat, 0))
                valor_vivo = f"{int(cur_val)} {stat} ({int(round(min_f))} min)"
                big_cur = f"{int(cur_val)}"
                min_chip = f"{int(round(min_f))} min"
                pct_of_line = (cur_val / max(line, 0.5)) * 100.0
                # Track escala [0 .. 1.25 * line] -> línea objetivo fija en 80% del track
                bar_fill_pct = min(100.0, max(0.0, (cur_val / (max(line, 0.5) * 1.25)) * 100.0))

                if status_code == 3:
                    pace_chip = f"{int(cur_val)} {stat}"
                    if not played or min_f <= 0.0:
                        margen_chip = "DNP"
                        bar_sub_txt = "DNP (0 min jugados)"
                        margen_txt = "DNP (0 min)"
                        semaforo = "⚪ PUSH / DNP"
                    elif cur_val == line:
                        margen_chip = "0.0"
                        bar_sub_txt = f"Final exacto {int(cur_val)} = {line:.1f}"
                        margen_txt = f"Exacto {int(cur_val)} = {line:.1f}"
                        semaforo = "⚪ PUSH"
                    elif (lado_u == "OVER" and cur_val > line) or (lado_u == "UNDER" and cur_val < line):
                        diff_f = abs(cur_val - line)
                        margen_chip = f"+{diff_f:.1f}"
                        bar_sub_txt = f"{pct_of_line:.0f}% de la línea · Final {int(cur_val)}"
                        margen_txt = f"Final {int(cur_val)} ({'+' if lado_u == 'OVER' else '-'}{diff_f:.1f} vs línea)"
                        semaforo = "✅ GANADA"
                    else:
                        diff_f = abs(cur_val - line)
                        margen_chip = f"-{diff_f:.1f}"
                        bar_sub_txt = f"{pct_of_line:.0f}% de la línea · Final {int(cur_val)}"
                        margen_txt = f"Final {int(cur_val)} (falló por {diff_f:.1f})"
                        semaforo = "❌ PERDIDA"
                else:
                    pace_proj = cur_val / max(frac, 0.16)
                    pace_chip = f"{pace_proj:.1f} {stat}"
                    if lado_u == "OVER":
                        if cur_val > line:
                            margen_chip = f"+{cur_val - line:.1f}"
                            bar_sub_txt = f"{pct_of_line:.0f}% · Línea superada (+{cur_val - line:.1f})"
                            margen_txt = f"Sobran +{cur_val - line:.1f} ✅"
                            semaforo = "🟢 COBRADA"
                        else:
                            falta = line - cur_val
                            margen_chip = f"-{falta:.1f}"
                            bar_sub_txt = f"{pct_of_line:.0f}% de la línea · Faltan {falta:.1f}"
                            margen_txt = f"Faltan {falta:.1f} (ritmo {pace_proj:.1f})"
                            if pace_proj >= line * 1.02:
                                semaforo = "🟢 EN LÍNEA"
                            elif pace_proj >= line * 0.78:
                                semaforo = "🟡 AJUSTADO"
                            else:
                                semaforo = "🔴 DIFÍCIL"
                    else:
                        if cur_val > line:
                            margen_chip = f"-{cur_val - line:.1f}"
                            bar_sub_txt = f"{pct_of_line:.0f}% · Superó la línea por +{cur_val - line:.1f}"
                            margen_txt = f"Pasado +{cur_val - line:.1f} ❌"
                            semaforo = "🔴 CAÍDO"
                        else:
                            sobra = line - cur_val
                            margen_chip = f"+{sobra:.1f}"
                            bar_sub_txt = f"{pct_of_line:.0f}% usado · Quedan {sobra:.1f} de colchón"
                            margen_txt = f"Margen {sobra:.1f} (ritmo {pace_proj:.1f})"
                            if pace_proj <= line * 0.95:
                                semaforo = "🟢 EN LÍNEA"
                            elif pace_proj <= line * 1.15:
                                semaforo = "🟡 AJUSTADO"
                            else:
                                semaforo = "🔴 DIFÍCIL"

        elif mtype in ("SPREAD", "ML"):
            entidad_disp = side or rd["seleccion"]
            mercado_disp = f"SPREAD {line:+.1f}" if (mtype == "SPREAD" and line is not None) else "ML"
            side_norm = normalize_name(side)
            h_full_n = normalize_name(f"{ht.get('teamCity', '')} {ht.get('teamName', '')}")
            is_home_pick = bool(side_norm and (side_norm == h_full_n or normalize_name(ht.get("teamName", "")) in side_norm or side_norm == normalize_name(h_tri)))
            pick_team_id = h_tid if is_home_pick else a_tid
            team_margin = (h_sc - a_sc) if is_home_pick else (a_sc - h_sc)
            tri_pick = h_tri if is_home_pick else a_tri
            valor_vivo = f"{tri_pick} {team_margin:+d} ({h_tri} {h_sc}-{a_sc} {a_tri})" if status_code in (2, 3) else "0 - 0"
            big_cur = f"{team_margin:+d}" if status_code in (2, 3) else "0"
            big_target = f"{line:+.1f}" if (mtype == "SPREAD" and line is not None) else "ML"
            bar_marker_pct = 50.0
            min_chip = status_txt or estado_partido

            if status_code == 1:
                bar_fill_pct = 50.0
                bar_sub_txt = f"Corte {big_target} · Por iniciar"
                pace_chip = "—"
                margen_chip = big_target
                margen_txt = f"Línea {line:+.1f}" if (mtype == "SPREAD" and line is not None) else "ML"
                semaforo = "⚪ POR INICIAR"
            else:
                adj = team_margin + (float(line) if (mtype == "SPREAD" and line is not None) else 0.0)
                # Barra centrada en 50% (adj=0), escala ±20 pts -> [5% .. 95%]
                bar_fill_pct = min(98.0, max(4.0, 50.0 + (adj / 20.0) * 48.0))
                margen_chip = f"{adj:+.1f}"
                pace_chip = f"{tri_pick} {team_margin:+d}"
                if status_code == 3:
                    bar_sub_txt = f"Margen final {team_margin:+d} · Neto {adj:+.1f}"
                    margen_txt = f"Margen final {team_margin:+d} (neto {adj:+.1f})"
                    semaforo = "✅ GANADA" if adj > 0 else ("❌ PERDIDA" if adj < 0 else "⚪ PUSH")
                else:
                    bar_sub_txt = f"Cubriendo por {adj:+.1f} pts" if adj >= 0 else f"Necesita {abs(adj):.1f} pts para cubrir"
                    margen_txt = f"Cubre {adj:+.1f}" if adj >= 0 else f"Faltan {abs(adj):.1f}"
                    if adj >= 2.5:
                        semaforo = "🟢 EN LÍNEA"
                    elif adj >= -3.0:
                        semaforo = "🟡 AJUSTADO"
                    else:
                        semaforo = "🔴 DIFÍCIL"

        elif mtype == "TOTAL" and line is not None:
            lado_u = side.upper()
            entidad_disp = f"{a_tri} @ {h_tri}"
            mercado_disp = f"{lado_u} {line:.1f} Pts"
            cur_tot = h_sc + a_sc
            valor_vivo = f"{cur_tot} pts totales" if status_code in (2, 3) else "0 pts"
            big_cur = f"{cur_tot}"
            big_target = f"{line:.1f}"
            bar_marker_pct = 80.0
            min_chip = status_txt or estado_partido
            pct_tot = (cur_tot / max(line, 1.0)) * 100.0
            bar_fill_pct = min(100.0, max(0.0, (cur_tot / (max(line, 1.0) * 1.25)) * 100.0))

            if status_code == 1:
                bar_fill_pct = 0.0
                bar_sub_txt = f"0% hacia O/U {line:.1f}"
                margen_chip = f"{line:.1f}"
                margen_txt = f"Línea {line:.1f}"
                semaforo = "⚪ POR INICIAR"
            elif status_code == 3:
                ok_t = (lado_u == "OVER" and cur_tot > line) or (lado_u == "UNDER" and cur_tot < line)
                pace_chip = f"{cur_tot} pts"
                margen_chip = f"{cur_tot - line:+.1f}"
                bar_sub_txt = f"{pct_tot:.0f}% · Final {cur_tot} vs {line:.1f}"
                margen_txt = f"Final {cur_tot} vs {line:.1f}"
                semaforo = "⚪ PUSH" if cur_tot == line else ("✅ GANADA" if ok_t else "❌ PERDIDA")
            else:
                pace_tot = cur_tot / max(frac, 0.16)
                pace_chip = f"{pace_tot:.0f} pts"
                if lado_u == "OVER":
                    if cur_tot > line:
                        margen_chip = f"+{cur_tot - line:.1f}"
                        bar_sub_txt = f"{pct_tot:.0f}% · Superó {line:.1f}"
                        margen_txt = f"Sobran +{cur_tot - line:.1f} ✅"
                        semaforo = "🟢 COBRADA"
                    else:
                        margen_chip = f"-{line - cur_tot:.1f}"
                        bar_sub_txt = f"{pct_tot:.0f}% · Faltan {line - cur_tot:.1f}"
                        margen_txt = f"Faltan {line - cur_tot:.1f} (ritmo {pace_tot:.0f})"
                        semaforo = "🟢 EN LÍNEA" if pace_tot >= line + 2 else ("🟡 AJUSTADO" if pace_tot >= line - 10 else "🔴 DIFÍCIL")
                else:
                    if cur_tot > line:
                        margen_chip = f"-{cur_tot - line:.1f}"
                        bar_sub_txt = f"{pct_tot:.0f}% · Superó {line:.1f}"
                        margen_txt = f"Pasado +{cur_tot - line:.1f} ❌"
                        semaforo = "🔴 CAÍDO"
                    else:
                        margen_chip = f"+{line - cur_tot:.1f}"
                        bar_sub_txt = f"{pct_tot:.0f}% usado · Quedan {line - cur_tot:.1f}"
                        margen_txt = f"Margen {line - cur_tot:.1f} (ritmo {pace_tot:.0f})"
                        semaforo = "🟢 EN LÍNEA" if pace_tot <= line - 2 else ("🟡 AJUSTADO" if pace_tot <= line + 10 else "🔴 DIFÍCIL")
        else:
            entidad_disp = rd["seleccion"]
            mercado_disp = mtype or rd.get("tipo", "")
            valor_vivo = marcador_disp
            big_cur = f"{h_sc}-{a_sc}"
            big_target = ""
            bar_fill_pct = 50.0 if status_code == 2 else (100.0 if status_code == 3 else 0.0)
            bar_sub_txt = reloj_disp
            min_chip = status_txt or estado_partido
            margen_txt = reloj_disp
            semaforo = "🟡 EN CURSO" if status_code == 2 else ("🏁 FINAL" if status_code == 3 else "⚪ POR INICIAR")

        st_val = float(rd["stake"])
        cu_val = float(rd["cuota"])
        rows_out.append({
            "id": int(rd["id"]),
            "game_id": gid_m,
            "home_tri": h_tri,
            "away_tri": a_tri,
            "home_score": h_sc,
            "away_score": a_sc,
            "home_team_id": h_tid,
            "away_team_id": a_tid,
            "status_code": status_code,
            "status_txt": status_txt,
            "market_type": mtype,
            "player_id": pid,
            "pick_team_id": pick_team_id,
            "partido": f"{a_tri} @ {h_tri}",
            "marcador": marcador_disp,
            "reloj": reloj_disp,
            "estado_partido": estado_partido,
            "entidad": entidad_disp,
            "mercado": mercado_disp,
            "valor_vivo": valor_vivo,
            "big_cur": big_cur,
            "big_target": big_target,
            "bar_fill_pct": round(bar_fill_pct, 1),
            "bar_marker_pct": round(bar_marker_pct, 1),
            "bar_sub_txt": bar_sub_txt,
            "min_chip": min_chip,
            "pace_chip": pace_chip,
            "margen_chip": margen_chip,
            "margen_txt": margen_txt,
            "semaforo": semaforo,
            "oncourt": oncourt,
            "cuota": cu_val,
            "stake": st_val,
            "retorno": round(st_val * cu_val, 2),
        })

    warn_msg = " | ".join(box_warnings) if box_warnings else None
    return rows_out, has_active, has_final, updated_str, warn_msg


def render_live_props_cash_html(live_rows):
    """
    Renderiza el tablero de Seguimiento en Vivo agrupado por partido estilo props.cash:
      - Cabecera de marcador por partido con escudos NBA, marcador grande y badge pulsante LIVE/FINAL/PREVIA.
      - Grid responsive (2 cols escritorio, 1 col móvil) de tarjetas oscuras con foto HD / escudo,
        valor vs línea en grande, barra de progreso dinámica con marca de línea y 4 píldoras de métricas.
    """
    css = """
    <style>
      @keyframes pcPulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.35; transform: scale(0.85); }
      }
      .pc-wrap { display: flex; flex-direction: column; gap: 14px; margin-top: 6px; }
      .pc-game-box {
        background: #131822;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 12px 14px 14px 14px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.32);
      }
      .pc-game-hdr {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
      }
      .pc-score-blk {
        display: flex;
        align-items: center;
        gap: 10px;
        font-weight: 800;
        color: #F8FAFC;
        font-size: 1.06rem;
        letter-spacing: 0.01em;
      }
      .pc-score-num {
        font-size: 1.24rem;
        font-weight: 900;
        color: #FFFFFF;
        background: #182030;
        border: 1px solid rgba(148, 163, 184, 0.18);
        padding: 2px 10px;
        border-radius: 8px;
        font-variant-numeric: tabular-nums;
      }
      .pc-logo { width: 28px; height: 28px; object-fit: contain; }
      .pc-hdr-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
      .pc-live-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 800;
        letter-spacing: 0.03em;
      }
      .pc-dot-pulse {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #22c55e;
        display: inline-block;
        animation: pcPulse 1.3s ease-in-out infinite;
      }
      .pc-count-pill {
        background: #162032;
        color: #94A3B8;
        border: 1px solid #243247;
        padding: 3px 9px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
      }
      .pc-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 12px;
      }
      @media (max-width: 780px) {
        .pc-grid { grid-template-columns: 1fr; }
      }
      .pc-card {
        background: #182030;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 13px;
        padding: 13px 14px;
        display: flex;
        flex-direction: column;
        gap: 10px;
      }
      .pc-card-top {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 10px;
      }
      .pc-left {
        display: flex;
        align-items: center;
        gap: 11px;
        min-width: 0;
        flex: 1;
      }
      .pc-avatar {
        width: 54px;
        height: 54px;
        border-radius: 12px;
        background: radial-gradient(circle at 50% 35%, #1E293B 0%, #0B0F17 85%);
        border: 1px solid #243247;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
      }
      .pc-avatar img.pc-head {
        width: 54px;
        height: 54px;
        object-fit: cover;
        object-position: top center;
      }
      .pc-avatar img.pc-team-ico {
        width: 38px;
        height: 38px;
        object-fit: contain;
      }
      .pc-init {
        font-size: 1.05rem;
        font-weight: 800;
        color: #94A3B8;
        display: none;
        align-items: center;
        justify-content: center;
        width: 100%;
        height: 100%;
      }
      .pc-name-row {
        display: flex;
        align-items: center;
        gap: 6px;
        flex-wrap: wrap;
      }
      .pc-name {
        color: #F8FAFC;
        font-size: 0.98rem;
        font-weight: 800;
        line-height: 1.2;
      }
      .pc-oncourt {
        background: rgba(34, 197, 94, 0.14);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.35);
        border-radius: 999px;
        padding: 1px 7px;
        font-size: 0.68rem;
        font-weight: 700;
      }
      .pc-pick-sub {
        color: #38bdf8;
        font-size: 0.82rem;
        font-weight: 700;
        margin-top: 3px;
        font-variant-numeric: tabular-nums;
      }
      .pc-right {
        text-align: right;
        flex-shrink: 0;
      }
      .pc-big-num {
        font-size: 1.32rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1.1;
      }
      .pc-big-target {
        font-size: 0.86rem;
        font-weight: 700;
        color: #64748B;
      }
      .pc-status-pill {
        display: inline-block;
        margin-top: 4px;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.69rem;
        font-weight: 800;
        letter-spacing: 0.03em;
      }
      .pc-bar-wrap { display: flex; flex-direction: column; gap: 4px; }
      .pc-bar-meta {
        display: flex;
        justify-content: space-between;
        font-size: 0.73rem;
        color: #94A3B8;
        font-weight: 600;
      }
      .pc-bar-track {
        position: relative;
        height: 10px;
        background: #0B0F17;
        border: 1px solid #1E293B;
        border-radius: 999px;
        overflow: hidden;
      }
      .pc-bar-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.3s ease;
      }
      .pc-bar-marker {
        position: absolute;
        top: 0;
        bottom: 0;
        width: 2px;
        background: rgba(255, 255, 255, 0.90);
        box-shadow: 0 0 6px rgba(255, 255, 255, 0.65);
      }
      .pc-chips {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 6px;
      }
      @media (max-width: 520px) {
        .pc-chips { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      }
      .pc-chip {
        background: #0B111C;
        border: 1px solid #1C2739;
        border-radius: 8px;
        padding: 5px 7px;
      }
      .pc-chip-lbl {
        color: #64748B;
        font-size: 0.63rem;
        font-weight: 700;
        letter-spacing: 0.05em;
      }
      .pc-chip-val {
        color: #E2E8F0;
        font-size: 0.78rem;
        font-weight: 800;
        margin-top: 1px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
      }
    </style>
    """

    # Agrupar apuestas por game_id conservando el orden
    groups = {}
    for r in live_rows:
        gid = r.get("game_id") or r.get("partido")
        groups.setdefault(gid, []).append(r)

    blocks_html = []
    for gid, g_rows in groups.items():
        g0 = g_rows[0]
        h_tri = html_escape(str(g0.get("home_tri", "LOC")))
        a_tri = html_escape(str(g0.get("away_tri", "VIS")))
        h_sc = int(g0.get("home_score", 0))
        a_sc = int(g0.get("away_score", 0))
        h_tid = int(g0.get("home_team_id", 0) or 0)
        a_tid = int(g0.get("away_team_id", 0) or 0)
        st_code = int(g0.get("status_code", 0) or 0)
        st_txt = html_escape(str(g0.get("status_txt") or g0.get("estado_partido", "")))

        logo_h = (
            f'<img class="pc-logo" src="https://cdn.nba.com/logos/nba/{h_tid}/global/L/logo.svg" onerror="this.style.display=\'none\'">'
            if h_tid else ""
        )
        logo_a = (
            f'<img class="pc-logo" src="https://cdn.nba.com/logos/nba/{a_tid}/global/L/logo.svg" onerror="this.style.display=\'none\'">'
            if a_tid else ""
        )

        if st_code == 2:
            pill_hdr = (
                f'<span class="pc-live-pill" style="background:rgba(34,197,94,0.14);color:#4ade80;border:1px solid rgba(34,197,94,0.38);">'
                f'<span class="pc-dot-pulse"></span> LIVE · {st_txt or "EN JUEGO"}</span>'
            )
            score_mid = f'<span class="pc-score-num">{h_sc} - {a_sc}</span>'
        elif st_code == 3:
            pill_hdr = (
                f'<span class="pc-live-pill" style="background:rgba(148,163,184,0.14);color:#cbd5e1;border:1px solid rgba(148,163,184,0.35);">'
                f'FINAL</span>'
            )
            score_mid = f'<span class="pc-score-num">{h_sc} - {a_sc}</span>'
        else:
            pill_hdr = (
                f'<span class="pc-live-pill" style="background:rgba(56,189,248,0.14);color:#38bdf8;border:1px solid rgba(56,189,248,0.35);">'
                f'PREVIA · {st_txt or "HOY"}</span>'
            )
            score_mid = '<span class="pc-score-num" style="color:#94A3B8;font-size:0.95rem;">vs</span>'

        n_b = len(g_rows)
        n_b_lbl = f"{n_b} apuesta" if n_b == 1 else f"{n_b} apuestas"

        cards_html = []
        for r in g_rows:
            sem = str(r.get("semaforo", "⚪ PENDIENTE"))
            if "🟢" in sem or "✅" in sem:
                accent, bg_p, bd_p = "#22c55e", "rgba(34,197,94,0.16)", "rgba(34,197,94,0.42)"
            elif "🟡" in sem:
                accent, bg_p, bd_p = "#f59e0b", "rgba(245,158,11,0.16)", "rgba(245,158,11,0.42)"
            elif "🔴" in sem or "❌" in sem:
                accent, bg_p, bd_p = "#ef4444", "rgba(239,68,68,0.16)", "rgba(239,68,68,0.42)"
            else:
                accent, bg_p, bd_p = "#64748b", "rgba(148,163,184,0.14)", "rgba(148,163,184,0.35)"

            mtype = str(r.get("market_type", "")).upper()
            pid = int(r.get("player_id", 0) or 0)
            p_tid = int(r.get("pick_team_id", 0) or 0)
            ent_txt = str(r.get("entidad", ""))
            initials = html_escape("".join([w[0] for w in ent_txt.split()[:2]]).upper() or "NB")

            if mtype == "PROP" and pid > 0:
                img_primary = f"https://ak-static.cms.nba.com/wp-content/uploads/headshots/nba/latest/260x190/{pid}.png"
                img_fallback = f"https://cdn.nba.com/headshots/nba/latest/260x190/{pid}.png"
                avatar_inner = (
                    f'<img class="pc-head" src="{img_primary}" alt="{initials}" '
                    f'onerror="if(!this.dataset.fb){{this.dataset.fb=1;this.src=\'{img_fallback}\';}}'
                    f'else{{this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';}}">'
                    f'<div class="pc-init">{initials}</div>'
                )
            elif p_tid > 0:
                logo_pick = f"https://cdn.nba.com/logos/nba/{p_tid}/global/L/logo.svg"
                avatar_inner = (
                    f'<img class="pc-team-ico" src="{logo_pick}" alt="{initials}" '
                    f'onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';">'
                    f'<div class="pc-init">{initials}</div>'
                )
            else:
                avatar_inner = f'<div class="pc-init" style="display:flex;">{initials}</div>'

            oncourt_badge = '<span class="pc-oncourt">● En cancha</span>' if r.get("oncourt") else ""
            target_part = f' <span class="pc-big-target">/ {html_escape(str(r.get("big_target", "")))}</span>' if r.get("big_target") else ""
            bar_fill = float(r.get("bar_fill_pct", 0.0))
            bar_mark = float(r.get("bar_marker_pct", 80.0))
            ret_txt = f"{float(r.get('stake', 0)):.1f} → {float(r.get('retorno', 0)):.1f}"

            cards_html.append(
                f'<div class="pc-card" style="border-top:2px solid {accent};">'
                f'  <div class="pc-card-top">'
                f'    <div class="pc-left">'
                f'      <div class="pc-avatar">{avatar_inner}</div>'
                f'      <div style="min-width:0;">'
                f'        <div class="pc-name-row"><span class="pc-name">{html_escape(ent_txt)}</span>{oncourt_badge}</div>'
                f'        <div class="pc-pick-sub">{html_escape(str(r.get("mercado", "")))} · @{float(r.get("cuota", 0)):.2f}</div>'
                f'      </div>'
                f'    </div>'
                f'    <div class="pc-right">'
                f'      <div class="pc-big-num">{html_escape(str(r.get("big_cur", "—")))}{target_part}</div>'
                f'      <span class="pc-status-pill" style="background:{bg_p};color:{accent};border:1px solid {bd_p};">{html_escape(sem)}</span>'
                f'    </div>'
                f'  </div>'
                f'  <div class="pc-bar-wrap">'
                f'    <div class="pc-bar-meta">'
                f'      <span>{html_escape(str(r.get("bar_sub_txt", "")))}</span>'
                f'      <span>#{r["id"]}</span>'
                f'    </div>'
                f'    <div class="pc-bar-track">'
                f'      <div class="pc-bar-fill" style="width:{bar_fill:.1f}%;background:{accent};"></div>'
                f'      <div class="pc-bar-marker" style="left:{bar_mark:.1f}%;"></div>'
                f'    </div>'
                f'  </div>'
                f'  <div class="pc-chips">'
                f'    <div class="pc-chip"><div class="pc-chip-lbl">MIN</div><div class="pc-chip-val">{html_escape(str(r.get("min_chip", "—")))}</div></div>'
                f'    <div class="pc-chip"><div class="pc-chip-lbl">RITMO PROY.</div><div class="pc-chip-val">{html_escape(str(r.get("pace_chip", "—")))}</div></div>'
                f'    <div class="pc-chip"><div class="pc-chip-lbl">MARGEN</div><div class="pc-chip-val">{html_escape(str(r.get("margen_chip", "—")))}</div></div>'
                f'    <div class="pc-chip"><div class="pc-chip-lbl">STAKE → RET.</div><div class="pc-chip-val">{ret_txt}</div></div>'
                f'  </div>'
                f'</div>'
            )

        blocks_html.append(
            f'<div class="pc-game-box">'
            f'  <div class="pc-game-hdr">'
            f'    <div class="pc-score-blk">{logo_h}<span>{h_tri}</span>{score_mid}<span>{a_tri}</span>{logo_a}</div>'
            f'    <div class="pc-hdr-right">{pill_hdr}<span class="pc-count-pill">{n_b_lbl}</span></div>'
            f'  </div>'
            f'  <div class="pc-grid">{"".join(cards_html)}</div>'
            f'</div>'
        )

    st.markdown(f'{css}<div class="pc-wrap">{"".join(blocks_html)}</div>', unsafe_allow_html=True)

def match_nba_player(odds_name, norm_players_map):
    norm = normalize_name(odds_name)
    if norm in norm_players_map:
        return norm_players_map[norm]
    parts = norm.split()
    if len(parts) >= 2:
        first_init, last = parts[0][0], parts[-1]
        for k, orig in norm_players_map.items():
            kp = k.split()
            if len(kp) >= 2 and kp[-1] == last and kp[0][0] == first_init:
                return orig
    return None

def match_team_in_df(team_name, df_teams):
    if df_teams.empty or not team_name:
        return None
    if team_name in df_teams["TEAM_NAME"].values:
        return team_name
    nickname = team_name.split()[-1].lower()
    for t in df_teams["TEAM_NAME"].values:
        if nickname in t.lower():
            return t
    return None

# ==========================================================
# MOTOR MATEMÁTICO Y ESTADÍSTICO PRO (POISSON + NORMAL + SCORE)
# ==========================================================
def norm_cdf(x, mu, sigma):
    if sigma <= 0.01:
        return 1.0 if x >= mu else 0.0
    return 0.5 * (1.0 + math.erf((x - mu) / (sigma * math.sqrt(2.0))))

def poisson_prob_over(line, lam):
    if lam <= 0.01:
        return 0.01
    k_max = int(math.floor(line))
    cdf = 0.0
    term = math.exp(-lam)
    for k in range(k_max + 1):
        if k > 0:
            term *= lam / k
        cdf += term
    return min(0.99, max(0.01, 1.0 - cdf))

def calcular_prob_over_modelo(linea, proj, std_dev, stat_col):
    if stat_col == "FG3M" or (stat_col in {"AST", "REB"} and linea <= 4.5):
        return poisson_prob_over(linea, proj), "Poisson"
    return min(0.99, max(0.01, 1.0 - norm_cdf(linea, proj, std_dev))), "Normal"

def comprimir_prob_t4(prob_model_over, novig_over=None, temp=3.5, w_mkt=0.20):
    """
    Compresión fija T4 (Temp 3.5 + 20% Mercado No-Vig en log-odds) SOLO para
    calcular EV Real y Kelly en pantalla sin sobreestimar el edge.
    No se guarda en `predicciones_reales` (allí va la prob cruda del modelo).
    """
    p_m = min(max(float(prob_model_over), 1e-4), 1.0 - 1e-4)
    lm = math.log(p_m / (1.0 - p_m))
    if novig_over is not None and 0.01 < float(novig_over) < 0.99:
        p_k = float(novig_over)
        lk = math.log(p_k / (1.0 - p_k))
        z = (1.0 - w_mkt) * (lm / temp) + w_mkt * lk
    else:
        z = lm / temp
    z = max(-50.0, min(50.0, z))
    p_t4 = 1.0 / (1.0 + math.exp(-z))
    return min(0.99, max(0.01, p_t4))


def calcular_ev_kelly(prob_real, cuota, bankroll, kelly_frac=0.25, max_stake=None, flat_unit=None):
    """
    Calcula probabilidad implícita, EV% y stake recomendado.
    - Si flat_unit está activo (modo Unidad Fija 1U), asigna 1U cuando EV > 0 (respetando max_stake).
    - En modo Kelly, aplica siempre el tope duro `max_stake` para proteger el bankroll.
    """
    if not cuota or cuota <= 1.01 or prob_real <= 0.0:
        return 0.0, -999.0, 0.0
    prob_imp = 1.0 / cuota
    ev = (prob_real * (cuota - 1.0)) - (1.0 - prob_real)
    b = cuota - 1.0
    if flat_unit is not None:
        stake = float(flat_unit) if ev > 0 else 0.0
    else:
        kelly_full = ((b * prob_real) - (1.0 - prob_real)) / b
        stake = max(0.0, kelly_full * kelly_frac * bankroll)
    if max_stake is not None and max_stake > 0:
        stake = min(stake, float(max_stake))
    return prob_imp * 100.0, ev * 100.0, stake

def asignar_grado(ev_pct, hit_l10_pct, std_min, salud_badge):
    if "Out" in salud_badge or "Doubtful" in salud_badge or ev_pct < 0:
        return "⛔ PASS"
    score = 0
    if ev_pct >= 8.0: score += 3
    elif ev_pct >= 4.5: score += 2
    elif ev_pct >= 2.0: score += 1

    if hit_l10_pct >= 70: score += 2
    elif hit_l10_pct >= 60: score += 1

    if std_min <= 4.5: score += 1
    if "Sano" in salud_badge: score += 1

    if score >= 6: return "🔥 A+"
    elif score >= 4: return "✅ A"
    elif score >= 2: return "🟡 B"
    return "⚪ C"

def calcular_score_quant(ev_pct, hit_l10_pct, prob_pct, std_min, salud_badge):
    if ev_pct <= 0 or "Out" in salud_badge or "Doubtful" in salud_badge:
        return 0.0
    pts_ev = min(ev_pct, 22.0) * 2.3
    pts_hit = (hit_l10_pct / 100.0) * 24.0
    pts_prob = (prob_pct / 100.0) * 16.0
    pts_est = 6.0 if std_min <= 4.5 else (3.0 if std_min <= 6.5 else 0.0)
    pts_sal = 3.4 if "Sano" in salud_badge else 0.0
    return round(min(100.0, pts_ev + pts_hit + pts_prob + pts_est + pts_sal), 1)

ENGINE_PERSIST_DIR = Path("data/cache")
TAB3_TRENDS_DISK_CACHE = Path("data/cache/tab3_trends_cache.pkl")


@st.cache_resource(show_spinner="Cargando motor Ridge + Platt desde disco...")
def get_cached_ml_engine(season_key: str):
    """Carga instantánea (<10ms) del motor Ridge+Platt persistido en disco (`data/cache/ridge_platt_<season>.pkl`)."""
    return LivePropEngine.load_or_train(
        season=season_key,
        df_teams=None,
        df_current_logs=None,
        cache_dir=Path("data/cache/nba"),
        save_dir=ENGINE_PERSIST_DIR,
        force_retrain=False,
        auto_retrain_on_stale=False,
    )


@st.cache_resource(show_spinner=False)
def get_cached_historical_logs_by_pid() -> dict:
    """Historial multi-temporada local agrupado por PLAYER_ID en memoria compartida (0 llamadas a red)."""
    df_h = load_local_historical_gamelogs(cache_dir=Path("data/cache/nba"))
    if df_h.empty:
        return {}
    return {int(pid): grp for pid, grp in df_h.groupby("PLAYER_ID", sort=False)}


def get_saved_engine_disk_status(season_key: str) -> tuple[bool, Path, float]:
    """Chequeo ultra-rápido (<1ms) sin deserializar ni entrenar para mostrar estado en barra lateral."""
    p_main = get_persistent_engine_path(season_key, save_dir=ENGINE_PERSIST_DIR)
    if p_main.exists():
        return True, p_main, float(p_main.stat().st_mtime)
    legacy_dir = Path("models/saved")
    if legacy_dir.exists():
        cands = [p for p in legacy_dir.glob(f"live_engine_{season_key}_*.pkl") if "_before_" not in p.name]
        if cands:
            newest = max(cands, key=lambda x: x.stat().st_mtime)
            return True, newest, float(newest.stat().st_mtime)
    return False, p_main, 0.0


def get_ml_runtime(season_key: str, df_teams_ref=None, usar_modelo_ml_flag: bool = True, need_hist: bool = True):
    """
    Carga diferida (lazy load) del motor Ridge+Platt y del historial multi-temporada.
    Solo se invoca dentro de las pestañas de proyección que lo necesitan (nunca antes de st.tabs).
    """
    if not usar_modelo_ml_flag:
        return None, {}, False
    try:
        eng = get_cached_ml_engine(season_key)
        if df_teams_ref is not None and not df_teams_ref.empty:
            teams_sig = (season_key, len(df_teams_ref))
            if st.session_state.get("_ml_teams_synced_sig") != teams_sig:
                eng.update_team_metrics(df_teams_ref)
                st.session_state["_ml_teams_synced_sig"] = teams_sig
        h_map = get_cached_historical_logs_by_pid() if need_hist else {}
        return eng, h_map, True
    except Exception as _ml_err:
        st.warning(f"⚠️ Motor Ridge+Platt no disponible ({_ml_err}); usando heurístico.")
        return None, {}, False


def _load_tab3_trends_disk_cache(expected_sig):
    if not TAB3_TRENDS_DISK_CACHE.exists():
        return None
    try:
        with open(TAB3_TRENDS_DISK_CACHE, "rb") as f:
            payload = pickle.load(f)
        if isinstance(payload, dict) and payload.get("sig") == expected_sig and isinstance(payload.get("df"), pd.DataFrame):
            return payload["df"]
    except Exception:
        return None
    return None


def _save_tab3_trends_disk_cache(sig, df_trends: pd.DataFrame):
    try:
        TAB3_TRENDS_DISK_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with open(TAB3_TRENDS_DISK_CACHE, "wb") as f:
            pickle.dump({"sig": sig, "df": df_trends}, f)
    except Exception:
        pass


def evaluar_prop_pro(
    df_p, stat_col, linea, cuota_over, cuota_under, bankroll, kelly_frac,
    df_teams, abbr_to_full, home_team=None, away_team=None,
    condicion_manual=None, rival_manual=None, b2b_override=None, usage_boost=1.0,
    ml_engine=None, usar_modelo_ml=False, hist_extra_df=None,
    max_stake=None, flat_unit=None, novig_over=None, premerged_ml_hist=None
):
    avg_l5 = df_p.head(5)[stat_col].mean()
    avg_l10 = df_p.head(10)[stat_col].mean()
    avg_season = df_p[stat_col].mean()
    std_dev = df_p.head(15)[stat_col].std()
    if pd.isna(std_dev) or std_dev < 0.5:
        std_dev = max(1.0, avg_season * 0.25)

    base_proj = (0.40 * avg_l5) + (0.35 * avg_l10) + (0.25 * avg_season)

    player_abbr = str(df_p.iloc[0]["MATCHUP"]).split()[0]
    player_team_full = abbr_to_full.get(player_abbr, "")
    player_matched = match_team_in_df(player_team_full, df_teams)

    condicion, rival_matched = condicion_manual, None
    if rival_manual and rival_manual != "Sin ajuste":
        rival_matched = match_team_in_df(rival_manual, df_teams)
    elif home_team and away_team:
        home_m = match_team_in_df(home_team, df_teams)
        away_m = match_team_in_df(away_team, df_teams)
        if player_matched and home_m and player_matched == home_m:
            condicion, rival_matched = "Local", away_m
        elif player_matched and away_m and player_matched == away_m:
            condicion, rival_matched = "Visitante", home_m

    loc_factor = 1.0
    if condicion:
        df_loc = df_p[df_p["LOC"] == condicion]
        if len(df_loc) >= 3 and avg_season > 0:
            loc_factor = 1.0 + (((df_loc[stat_col].mean() / avg_season) - 1.0) * 0.5)

    opp_factor, pace_factor, matchup_txt = 1.0, 1.0, "Sin ajuste"
    opp_col = f"OPP_{stat_col}"

    if rival_matched and not df_teams.empty and opp_col in df_teams.columns:
        r_row = df_teams[df_teams["TEAM_NAME"] == rival_matched].iloc[0]
        league_avg_opp = df_teams[opp_col].mean()
        league_avg_pace = df_teams["PACE"].mean()

        opp_factor = 1.0 + (((r_row[opp_col] / league_avg_opp) - 1.0) * 0.75)
        if player_matched:
            p_row = df_teams[df_teams["TEAM_NAME"] == player_matched].iloc[0]
            exp_pace = (p_row["PACE"] + r_row["PACE"]) / 2.0
        else:
            exp_pace = r_row["PACE"]
        pace_factor = 1.0 + (((exp_pace / league_avg_pace) - 1.0) * 0.5)

        df_ranked = df_teams.sort_values(by=opp_col, ascending=False).reset_index(drop=True)
        rank_pos = int(df_ranked[df_ranked["TEAM_NAME"] == rival_matched].index[0]) + 1
        loc_tag = "Loc" if condicion == "Local" else ("Vis" if condicion == "Visitante" else "-")
        matchup_txt = f"#{rank_pos} vs {rival_matched.split()[-1]} ({loc_tag})"

    dias_desc, auto_b2b = detectar_descanso(df_p)
    es_b2b = auto_b2b if b2b_override is None else b2b_override
    b2b_factor = 0.96 if es_b2b else 1.0

    hit_l10 = float((df_p.head(10)[stat_col] > linea).mean())
    model_version = "heuristico_v3.3"
    opp_adj_ml = 0.0

    if usar_modelo_ml and ml_engine is not None and stat_col in ml_engine.models:
        if premerged_ml_hist is not None and not premerged_ml_hist.empty:
            hist_combined = premerged_ml_hist
        elif hist_extra_df is not None and not hist_extra_df.empty:
            hist_combined = pd.concat([hist_extra_df, df_p], ignore_index=True)
            if "GAME_ID" in hist_combined.columns:
                hist_combined = hist_combined.drop_duplicates(subset=["GAME_ID"], keep="last")
            elif "GAME_DATE_DT" in hist_combined.columns:
                hist_combined = hist_combined.drop_duplicates(subset=["GAME_DATE_DT"], keep="last")
        else:
            hist_combined = df_p

        ml_out = ml_engine.predict_prop(
            player_hist=hist_combined,
            stat_col=stat_col,
            line=float(linea),
            is_home=(condicion == "Local"),
            opponent=rival_matched or "",
            target_date=pd.Timestamp(datetime.now().date()),
            usage_boost=float(usage_boost),
        )
        proj_final = ml_out["proj"]
        base_proj = ml_out["base_proj"]
        std_dev = ml_out["std_dev"]
        dist_name = ml_out["dist_name"]
        prob_over = ml_out["prob_over"]
        prob_under = ml_out["prob_under"]
        opp_adj_ml = ml_out["opp_adj"]
        model_version = ml_out["model_version"]
        factors_dict = {
            "Localía": 1.0,
            "Rival": 1.0 + (opp_adj_ml / max(base_proj, 1.0)),
            "Pace": 1.0,
            "B2B": 1.0,
            "Usage": usage_boost,
            "Def. Rival (pts)": opp_adj_ml,
        }
    else:
        proj_final = base_proj * loc_factor * opp_factor * pace_factor * b2b_factor * usage_boost
        prob_over_dist, dist_name = calcular_prob_over_modelo(linea, proj_final, std_dev, stat_col)
        prob_over = (0.75 * prob_over_dist) + (0.25 * hit_l10)
        prob_under = 1.0 - prob_over
        factors_dict = {
            "Localía": loc_factor,
            "Rival": opp_factor,
            "Pace": pace_factor,
            "B2B": b2b_factor,
            "Usage": usage_boost,
        }

    # Probabilidad implícita No-Vig del mercado para compresión T4
    novig_use = novig_over
    if novig_use is None:
        if cuota_over and cuota_over > 1.01 and cuota_under and cuota_under > 1.01:
            p_oi, p_ui = 1.0 / float(cuota_over), 1.0 / float(cuota_under)
            novig_use = p_oi / (p_oi + p_ui)
        elif cuota_over and cuota_over > 1.01:
            novig_use = 1.0 / float(cuota_over)
        elif cuota_under and cuota_under > 1.01:
            novig_use = 1.0 - (1.0 / float(cuota_under))

    # Compresión T4 SOLO para EV Real y Kelly mostrados en pantalla (la cruda se conserva intacta)
    prob_over_t4 = comprimir_prob_t4(prob_over, novig_use)
    prob_under_t4 = 1.0 - prob_over_t4

    # EV crudo del modelo (para guardar en predicciones_reales sin contaminación)
    _, ev_o_raw, _ = calcular_ev_kelly(prob_over, cuota_over, bankroll, kelly_frac, max_stake=max_stake, flat_unit=flat_unit)
    _, ev_u_raw, _ = calcular_ev_kelly(prob_under, cuota_under, bankroll, kelly_frac, max_stake=max_stake, flat_unit=flat_unit)

    # EV Real (T4) y Stake (Unidad Fija 1U o Kelly con Tope sobre T4)
    _, ev_o, stake_o = calcular_ev_kelly(prob_over_t4, cuota_over, bankroll, kelly_frac, max_stake=max_stake, flat_unit=flat_unit)
    _, ev_u, stake_u = calcular_ev_kelly(prob_under_t4, cuota_under, bankroll, kelly_frac, max_stake=max_stake, flat_unit=flat_unit)

    min_l5 = float(df_p.head(5)["MIN_NUM"].mean())
    std_min = float(df_p.head(10)["MIN_NUM"].std()) if len(df_p) >= 2 else 3.0
    if pd.isna(std_min):
        std_min = 3.0

    # Elegir lado preferido del modelo que tenga cuota real (> 1.01)
    if cuota_over > 1.01 and cuota_under > 1.01:
        lado = "OVER" if prob_over >= prob_under else "UNDER"
    elif cuota_over > 1.01:
        lado = "OVER"
    elif cuota_under > 1.01:
        lado = "UNDER"
    else:
        lado = "NONE"

    prob_model_pick = prob_over if lado == "OVER" else (prob_under if lado == "UNDER" else 0.5)
    prob_t4_pick = prob_over_t4 if lado == "OVER" else (prob_under_t4 if lado == "UNDER" else 0.5)
    alerta_discrepancia = "⚠️ Discrepancia >72%: revisar lesiones/titulares" if prob_model_pick > 0.72 else "OK"

    return {
        "lado": lado,
        "proj": proj_final,
        "base_proj": base_proj,
        "std_dev": std_dev,
        "dist_name": dist_name,
        "model_version": model_version,
        "prob_over": prob_over,
        "prob_under": prob_under,
        "prob_over_t4": prob_over_t4,
        "prob_under_t4": prob_under_t4,
        "prob_model_pick": prob_model_pick,
        "prob_t4_pick": prob_t4_pick,
        "alerta_discrepancia": alerta_discrepancia,
        "hit_l10_over": hit_l10,
        "hit_l10_pick": hit_l10 if lado == "OVER" else (1.0 - hit_l10),
        "ev_over": ev_o,
        "ev_under": ev_u,
        "ev_pick": ev_o if lado == "OVER" else (ev_u if lado == "UNDER" else -999.0),
        "ev_pick_raw": ev_o_raw if lado == "OVER" else (ev_u_raw if lado == "UNDER" else -999.0),
        "stake_over": stake_o,
        "stake_under": stake_u,
        "stake_pick": stake_o if lado == "OVER" else (stake_u if lado == "UNDER" else 0.0),
        "cuota_pick": cuota_over if lado == "OVER" else (cuota_under if lado == "UNDER" else 0.0),
        "matchup_txt": matchup_txt,
        "player_team": player_team_full,
        "min_l5": min_l5,
        "std_min": std_min,
        "es_b2b": es_b2b,
        "dias_desc": dias_desc,
        "opp_adj": opp_adj_ml,
        "factors": factors_dict,
    }

@st.cache_data(ttl=1800, show_spinner=False)
def get_team_gamelogs(season, force_refresh: bool = False):
    """Carga los gamelogs oficiales de equipos disk-first (<10ms desde parquet local) para L10 y B2B."""
    pq_path = Path("data/cache/nba") / f"gamelog_{season}_T.parquet"
    df = pd.DataFrame()
    if not force_refresh and pq_path.exists():
        try:
            df = pd.read_parquet(pq_path)
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        try:
            lg = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation="T",
                timeout=15,
            )
            df = lg.get_data_frames()[0]
            if not df.empty:
                pq_path.parent.mkdir(parents=True, exist_ok=True)
                df.to_parquet(pq_path)
        except Exception:
            df = pd.DataFrame()

    if df.empty and pq_path.exists():
        try:
            df = pd.read_parquet(pq_path)
        except Exception:
            df = pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    for c in ("PTS", "FGA", "FTA", "OREB", "TOV", "MIN"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


@st.cache_data(ttl=1800, show_spinner=False)
def compute_team_l10_metrics(df_team_logs):
    """
    Calcula OFF_RTG, DEF_RTG, NET_RTG, PACE de los últimos 10 partidos (L10) por equipo
    usando posesiones oficiales NBA (FGA + 0.44*FTA - OREB + TOV) y la fecha del último juego.
    """
    if df_team_logs is None or df_team_logs.empty or "GAME_ID" not in df_team_logs.columns:
        return {}

    df = df_team_logs.copy()
    df["POSS_RAW"] = (df["FGA"] + 0.44 * df["FTA"] - df["OREB"] + df["TOV"]).clip(lower=60.0)

    opp_df = df[["GAME_ID", "TEAM_ID", "PTS", "POSS_RAW"]].rename(
        columns={"TEAM_ID": "OPP_TEAM_ID", "PTS": "OPP_PTS", "POSS_RAW": "OPP_POSS"}
    )
    paired = df.merge(opp_df, on="GAME_ID")
    paired = paired[paired["TEAM_ID"] != paired["OPP_TEAM_ID"]].copy()
    if paired.empty:
        return {}

    paired["GAME_POSS"] = 0.5 * (paired["POSS_RAW"] + paired["OPP_POSS"])
    paired["MIN_SAFE"] = paired["MIN"].clip(lower=200.0)
    paired["PACE_G"] = paired["GAME_POSS"] * (240.0 / paired["MIN_SAFE"])
    paired["OFF_G"] = (paired["PTS"] / paired["GAME_POSS"]) * 100.0
    paired["DEF_G"] = (paired["OPP_PTS"] / paired["GAME_POSS"]) * 100.0

    out = {}
    for t_name, grp in paired.groupby("TEAM_NAME"):
        g_sorted = grp.sort_values("GAME_DATE_DT", ascending=False)
        l10 = g_sorted.head(10)
        off_l10 = float(l10["OFF_G"].mean())
        def_l10 = float(l10["DEF_G"].mean())
        pace_l10 = float(l10["PACE_G"].mean())
        last_dt = g_sorted["GAME_DATE_DT"].dropna().max()
        out[str(t_name)] = {
            "OFF_L10": off_l10,
            "DEF_L10": def_l10,
            "NET_L10": off_l10 - def_l10,
            "PACE_L10": pace_l10,
            "LAST_GAME_DT": last_dt,
            "N_L10": len(l10),
        }
    return out


def get_team_b2b_info(team_name, team_l10_map, target_date_str=None):
    """Devuelve (rest_days, is_b2b) para un equipo respecto a la fecha del partido."""
    info = team_l10_map.get(team_name) if team_l10_map else None
    if not info or pd.isna(info.get("LAST_GAME_DT")):
        return None, False
    if target_date_str:
        try:
            ref_dt = pd.Timestamp(target_date_str).normalize()
        except Exception:
            ref_dt = pd.Timestamp((datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d"))
    else:
        ref_dt = pd.Timestamp((datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d"))
    last_dt = pd.Timestamp(info["LAST_GAME_DT"]).normalize()
    rest_days = int((ref_dt - last_dt).days) - 1
    if rest_days < 0:
        return 0, False
    return rest_days, (rest_days == 0)


def build_hybrid_team_metrics(team_row, team_l10_map, w_season=0.60, w_l10=0.40):
    """Combina 60% rating de temporada + 40% forma reciente L10."""
    t_name = str(team_row["TEAM_NAME"])
    off_s = float(team_row["OFF_RATING"])
    def_s = float(team_row["DEF_RATING"])
    pace_s = float(team_row["PACE"])
    net_s = float(team_row["NET_RATING"])

    l10 = team_l10_map.get(t_name) if team_l10_map else None
    if l10 and l10.get("N_L10", 0) >= 3:
        off_l10 = float(l10["OFF_L10"])
        def_l10 = float(l10["DEF_L10"])
        pace_l10 = float(l10["PACE_L10"])
        net_l10 = float(l10["NET_L10"])
        off_h = w_season * off_s + w_l10 * off_l10
        def_h = w_season * def_s + w_l10 * def_l10
        pace_h = w_season * pace_s + w_l10 * pace_l10
        net_h = off_h - def_h
    else:
        off_l10, def_l10, pace_l10, net_l10 = off_s, def_s, pace_s, net_s
        off_h, def_h, pace_h, net_h = off_s, def_s, pace_s, net_s

    return {
        "TEAM_NAME": t_name,
        "W": int(team_row.get("W", 0)),
        "L": int(team_row.get("L", 0)),
        "OFF_SEASON": off_s,
        "DEF_SEASON": def_s,
        "NET_SEASON": net_s,
        "PACE_SEASON": pace_s,
        "OFF_L10": off_l10,
        "DEF_L10": def_l10,
        "NET_L10": net_l10,
        "PACE_L10": pace_l10,
        "OFF_RATING": off_h,
        "DEF_RATING": def_h,
        "NET_RATING": net_h,
        "PACE": pace_h,
    }


def calcular_ajuste_lesiones_equipo(
    team_full_name,
    team_inj_map,
    df_player_logs,
    norm_players_map,
    all_players,
    max_cap=8.0,
):
    """
    Calcula el ajuste estimado en puntos por bajas reales de ESPN:
      - Out = peso 1.0, Doubtful = peso 0.6 (Questionable/DTD = 0.0).
      - Solo jugadores de rotación (>= 15 min promedio en la temporada).
      - Impacto sobre reemplazo escalado por producción (PTS, AST, REB) y minutos,
        con tope máximo de -8.0 pts por equipo.
    Retorna (adj_pts <= 0.0, lista_detalles).
    """
    if not team_full_name or not team_inj_map or df_player_logs is None or df_player_logs.empty:
        return 0.0, []

    nick = str(team_full_name).split()[-1].lower()
    inj_list = team_inj_map.get(nick, [])
    if not inj_list:
        return 0.0, []

    detalles = []
    total_impact = 0.0
    seen_pids = set()

    for item in inj_list:
        est_low = str(item.get("Estado", "")).lower()
        if "out" in est_low:
            w_st, tag_st = 1.0, "Out"
        elif "doubtful" in est_low:
            w_st, tag_st = 0.6, "Doubtful"
        else:
            continue

        raw_name = str(item.get("Jugador", "")).strip()
        matched = match_nba_player(raw_name, norm_players_map)
        if not matched or matched not in all_players:
            continue
        pid = int(all_players[matched])
        if pid in seen_pids:
            continue
        seen_pids.add(pid)

        sub = df_player_logs[df_player_logs["PLAYER_ID"] == pid]
        if sub.empty or len(sub) < 2:
            continue
        avg_min = float(sub["MIN_NUM"].mean())
        if avg_min < 15.0:
            continue

        avg_pts = float(sub["PTS"].mean())
        avg_ast = float(sub["AST"].mean())
        avg_reb = float(sub["REB"].mean())
        prod = avg_pts + 0.50 * avg_ast + 0.35 * avg_reb
        min_share = min(1.0, avg_min / 36.0)
        pts_imp = round((0.14 * prod) * (0.55 + 0.45 * min_share) * w_st, 2)
        if pts_imp <= 0.05:
            continue

        total_impact += pts_imp
        detalles.append({
            "jugador": matched,
            "estado": tag_st,
            "min": round(avg_min, 1),
            "pts": round(avg_pts, 1),
            "impacto": -pts_imp,
        })

    detalles.sort(key=lambda x: x["impacto"])
    adj_final = -round(min(float(max_cap), total_impact), 2)
    return adj_final, detalles


def calcular_novig_2way(odds_a, odds_b=None):
    """Probabilidad implícita sin vig del mercado para un mercado de partido (ML, Spread, O/U)."""
    if odds_a and float(odds_a) > 1.01 and odds_b and float(odds_b) > 1.01:
        ia = 1.0 / float(odds_a)
        ib = 1.0 / float(odds_b)
        return ia / (ia + ib)
    if odds_a and float(odds_a) > 1.01:
        return min(0.95, max(0.05, (1.0 / float(odds_a)) / 1.045))
    return 0.5


def comprimir_prob_mc_t4(p_raw, p_novig=None, temp=2.5, w_model=0.45, w_mkt=0.55):
    """
    Compresión tipo T4 para partidos (Monte Carlo):
      1. Comprime la discrepancia (logit(p_raw) - logit(p_novig)) con temperatura T = 2.5
         centrada en el prior del mercado (así p_t4 queda siempre entre p_raw y p_novig,
         evitando EV fantasma en underdogs ML y preservando simetría exacta p_A + p_B = 1).
      2. Mezcla con el mercado eficiente sin vig: p_t4 = 0.45 * p_temp + 0.55 * p_novig.
    """
    p_r = min(max(float(p_raw), 1e-4), 1.0 - 1e-4)
    lr = math.log(p_r / (1.0 - p_r))
    if p_novig is not None and 0.01 < float(p_novig) < 0.99:
        p_nv = float(p_novig)
        lnv = math.log(p_nv / (1.0 - p_nv))
        z = max(-50.0, min(50.0, lnv + (lr - lnv) / float(temp)))
        p_temp = 1.0 / (1.0 + math.exp(-z))
        p_t4 = (float(w_model) * p_temp) + (float(w_mkt) * p_nv)
    else:
        z = max(-50.0, min(50.0, lr / float(temp)))
        p_t4 = 1.0 / (1.0 + math.exp(-z))
    return min(0.98, max(0.02, p_t4))


def simular_partido_montecarlo_pro(
    h_row,
    a_row,
    n_sims=10000,
    rho=0.25,
    league_avg_rtg=None,
    hca=2.4,
    inj_adj_home=0.0,
    inj_adj_away=0.0,
    b2b_adj_home=0.0,
    b2b_adj_away=0.0,
):
    """
    Simulación Monte Carlo bivariada usando fórmula aditiva estándar NBA + ajustes
    de bajas ESPN y fatiga Back-to-Back:
      h_rtg = OFF_H + DEF_A - league_avg_rtg + (hca / 2)
      a_rtg = OFF_A + DEF_H - league_avg_rtg - (hca / 2)
    Los ajustes de lesiones (negativos) reducen principalmente la ofensiva propia (80%)
    y ligeramente la solidez defensiva (-20% al rival), preservando el 100% del impacto
    neto sobre el margen proyectado.
    """
    exp_pace = (float(h_row["PACE"]) + float(a_row["PACE"])) / 2.0
    if league_avg_rtg is None or pd.isna(league_avg_rtg) or league_avg_rtg <= 0:
        league_avg_rtg = (
            float(h_row["OFF_RATING"]) + float(h_row["DEF_RATING"])
            + float(a_row["OFF_RATING"]) + float(a_row["DEF_RATING"])
        ) / 4.0

    half_hca = float(hca) / 2.0
    h_rtg = float(h_row["OFF_RATING"]) + float(a_row["DEF_RATING"]) - float(league_avg_rtg) + half_hca
    a_rtg = float(a_row["OFF_RATING"]) + float(h_row["DEF_RATING"]) - float(league_avg_rtg) - half_hca

    mean_h = (h_rtg * exp_pace) / 100.0
    mean_a = (a_rtg * exp_pace) / 100.0

    # Aplicar ajustes de lesiones (tope -8.0 por equipo) y fatiga B2B (-1.5 loc / -2.2 vis)
    mean_h = max(75.0, mean_h + 0.80 * float(inj_adj_home) - 0.20 * float(inj_adj_away) + float(b2b_adj_home))
    mean_a = max(75.0, mean_a + 0.80 * float(inj_adj_away) - 0.20 * float(inj_adj_home) + float(b2b_adj_away))

    std_team = 11.2
    cov = [[std_team**2, rho * std_team**2], [rho * std_team**2, std_team**2]]
    rng = np.random.default_rng(42)
    sims = rng.multivariate_normal([mean_h, mean_a], cov, size=n_sims)
    return sims[:, 0], sims[:, 1], mean_h, mean_a, exp_pace


def evaluar_partido_para_top(
    game_obj,
    df_teams,
    bankroll,
    kelly_frac,
    max_stake=None,
    flat_unit=None,
    team_l10_map=None,
    team_inj_map=None,
    df_player_logs=None,
    norm_players_map=None,
    all_players=None,
):
    """
    Evalúa ML Local, ML Visitante, Spread (Local y Visitante) y Total O/U usando:
      - Ratings híbridos 60% Temporada + 40% L10
      - Ajuste automático por bajas ESPN y fatiga B2B
      - Compresión T4 anclada al mercado (T=2.5, 45% modelo + 55% no-vig Vegas)
    """
    hm = match_team_in_df(game_obj["home"], df_teams)
    am = match_team_in_df(game_obj["away"], df_teams)
    if not hm or not am:
        return []

    h_raw = df_teams[df_teams["TEAM_NAME"] == hm].iloc[0]
    a_raw = df_teams[df_teams["TEAM_NAME"] == am].iloc[0]
    h_hyb = build_hybrid_team_metrics(h_raw, team_l10_map)
    a_hyb = build_hybrid_team_metrics(a_raw, team_l10_map)

    mc_commence = game_obj.get("commence_time") or game_obj.get("commence")
    mc_game_date = utc_to_nba_date(mc_commence)

    # Lesiones ESPN + B2B automáticos
    inj_h, det_inj_h = calcular_ajuste_lesiones_equipo(hm, team_inj_map, df_player_logs, norm_players_map, all_players)
    inj_a, det_inj_a = calcular_ajuste_lesiones_equipo(am, team_inj_map, df_player_logs, norm_players_map, all_players)
    _, b2b_h = get_team_b2b_info(hm, team_l10_map, mc_game_date)
    _, b2b_a = get_team_b2b_info(am, team_l10_map, mc_game_date)
    b2b_adj_h = -1.5 if b2b_h else 0.0
    b2b_adj_a = -2.2 if b2b_a else 0.0

    lg_avg_rtg = float(df_teams["OFF_RATING"].mean()) if "OFF_RATING" in df_teams.columns else None
    sim_h, sim_a, mean_h, mean_a, _ = simular_partido_montecarlo_pro(
        h_hyb,
        a_hyb,
        n_sims=6000,
        league_avg_rtg=lg_avg_rtg,
        inj_adj_home=inj_h,
        inj_adj_away=inj_a,
        b2b_adj_home=b2b_adj_h,
        b2b_adj_away=b2b_adj_a,
    )

    margin = sim_h - sim_a
    totals = sim_h + sim_a
    margen_proy = mean_h - mean_a
    total_proy = mean_h + mean_a

    p_home_raw = float(np.mean(margin > 0))
    p_away_raw = 1.0 - p_home_raw
    p_novig_ml_h = calcular_novig_2way(game_obj.get("ml_home"), game_obj.get("ml_away"))
    p_novig_ml_a = 1.0 - p_novig_ml_h

    partido_lbl = f"{game_obj['away'].split()[-1]} @ {game_obj['home'].split()[-1]}"
    bajas_lbl = f"Loc {inj_h:+.1f} / Vis {inj_a:+.1f}" if (inj_h < 0 or inj_a < 0) else "0"
    b2b_lbl = " · ".join([x for x in ["B2B Loc" if b2b_h else "", "B2B Vis" if b2b_a else ""] if x]) or "MC Híb L10"

    diff_sp_vegas = abs(margen_proy - (-float(game_obj["spread_home"]))) if game_obj.get("spread_home", 0.0) != 0.0 else 0.0
    diff_tot_vegas = abs(total_proy - float(game_obj["total_line"])) if game_obj.get("total_line", 0.0) > 100 else 0.0
    alerta_vegas_sp = "⚠️ Discrepancia extrema vs Vegas" if diff_sp_vegas > 4.5 else "OK"
    alerta_vegas_tot = "⚠️ Discrepancia extrema vs Vegas" if diff_tot_vegas > 7.0 else "OK"

    candidatos = [
        ("ML", f"{game_obj['home']} ML", p_home_raw, p_novig_ml_h, game_obj["ml_home"], game_obj["ml_home_book"], f"Proy {mean_h:.1f}-{mean_a:.1f}", "ML", game_obj["home"], None, alerta_vegas_sp),
        ("ML", f"{game_obj['away']} ML", p_away_raw, p_novig_ml_a, game_obj["ml_away"], game_obj["ml_away_book"], f"Proy {mean_a:.1f}-{mean_h:.1f}", "ML", game_obj["away"], None, alerta_vegas_sp),
    ]
    if game_obj["total_line"] > 100:
        ou_exact = round(float(game_obj["total_line"]) * 2.0) / 2.0
        p_over_raw = float(np.mean(totals > ou_exact))
        p_under_raw = 1.0 - p_over_raw
        p_novig_ov = calcular_novig_2way(game_obj.get("total_over_odds"), game_obj.get("total_under_odds"))
        candidatos.append(("O/U", f"OVER {ou_exact:.1f} Pts", p_over_raw, p_novig_ov, game_obj["total_over_odds"], game_obj["total_over_book"], f"Total {total_proy:.1f}", "TOTAL", "OVER", ou_exact, alerta_vegas_tot))
        candidatos.append(("O/U", f"UNDER {ou_exact:.1f} Pts", p_under_raw, 1.0 - p_novig_ov, game_obj["total_under_odds"], game_obj["total_under_book"], f"Total {total_proy:.1f}", "TOTAL", "UNDER", ou_exact, alerta_vegas_tot))

    if game_obj["spread_home"] != 0.0:
        sp_exact = round(float(game_obj["spread_home"]) * 2.0) / 2.0
        p_cov_h = float(np.mean((margin + sp_exact) > 0))
        p_cov_a = float(np.mean((margin + sp_exact) < 0))
        p_novig_sp_h = calcular_novig_2way(game_obj.get("spread_home_odds"), game_obj.get("spread_away_odds"))
        if game_obj.get("spread_home_odds", 0.0) > 1.05:
            candidatos.append((
                "SPREAD",
                f"{game_obj['home']} {sp_exact:+.1f}",
                p_cov_h,
                p_novig_sp_h,
                game_obj["spread_home_odds"],
                game_obj["spread_home_book"],
                f"Margen {margen_proy:+.1f}",
                "SPREAD",
                game_obj["home"],
                sp_exact,
                alerta_vegas_sp,
            ))
        if game_obj.get("spread_away_odds", 0.0) > 1.05:
            sp_away = round(-sp_exact * 2.0) / 2.0
            candidatos.append((
                "SPREAD",
                f"{game_obj['away']} {sp_away:+.1f}",
                p_cov_a,
                1.0 - p_novig_sp_h,
                game_obj["spread_away_odds"],
                game_obj.get("spread_away_book", "N/A"),
                f"Margen {-margen_proy:+.1f}",
                "SPREAD",
                game_obj["away"],
                sp_away,
                alerta_vegas_sp,
            ))

    picks = []
    for mkt, sel, p_raw, p_nv, cuota, book, proy_txt, mtype_s, side_s, line_s, alerta_v in candidatos:
        if not cuota or cuota <= 1.05 or book == "N/A":
            continue
        p_t4 = comprimir_prob_mc_t4(p_raw, p_nv)
        _, ev_t4, stake_t4 = calcular_ev_kelly(p_t4, cuota, bankroll, kelly_frac, max_stake=max_stake, flat_unit=flat_unit)
        if ev_t4 <= 0:
            continue
        alerta_final = alerta_v if alerta_v != "OK" else ("⚠️ Discrepancia >72%: revisar bajas" if p_raw > 0.72 else "OK")
        score = calcular_score_quant(ev_t4, p_t4 * 100.0, p_t4 * 100.0, 3.0, "✅ Sano")
        grado = asignar_grado(ev_t4, p_t4 * 100.0, 3.0, "✅ Sano")
        picks.append({
            "Score": score,
            "Grado": grado,
            "Tipo": "Partido (MC)",
            "Partido": partido_lbl,
            "Entidad": partido_lbl,
            "Pick": sel,
            "Mercado": mkt,
            "Mejor Casa": book,
            "Casas": game_obj.get("books_count", 1),
            "2-Way": True,
            "Cuota": round(cuota, 2),
            "Proyección": proy_txt,
            "Prob. %": round(p_t4 * 100.0, 1),
            "Prob Modelo %": round(p_raw * 100.0, 1),
            "Prob T4 %": round(p_t4 * 100.0, 1),
            "Hit L10 %": round(p_t4 * 100.0, 0),
            "Min L5": 48.0,
            "Salud": "✅ Equipo",
            "Bajas Eq.": bajas_lbl,
            "Alerta": alerta_final,
            "EV %": round(ev_t4, 2),
            "Stake Kelly": round(stake_t4, 2),
            "Matchup": b2b_lbl,
            "_game_date": mc_game_date,
            "_commence_time_utc": mc_commence,
            "_player_id": None,
            "_player_name": None,
            "_team_home": game_obj["home"],
            "_team_away": game_obj["away"],
            "_market_type": mtype_s,
            "_stat": None,
            "_side": side_s,
            "_line": line_s,
        })
    return picks

def color_ev_cell(val):
    if val >= 6.0:
        return "background-color: #1b5e20; color: white; font-weight: bold"
    elif val > 0:
        return "background-color: #2e7d32; color: white"
    return "background-color: #7f0000; color: white"


STAT_LABELS_ES = {
    "PTS": "Puntos",
    "REB": "Rebotes",
    "AST": "Asistencias",
    "FG3M": "Triples",
    "PRA": "PTS+REB+AST",
    "PR": "PTS+REB",
    "PA": "PTS+AST",
    "RA": "REB+AST",
}


def build_props_trends_df(
    odds_games_parsed,
    df_all_logs,
    all_players,
    norm_players_map,
    df_teams,
    abbr_to_full,
    full_to_abbr,
    player_inj_map,
    bankroll,
    kelly_frac,
    max_stake_val,
    flat_unit_val,
    ml_engine,
    usar_modelo_ml,
    hist_logs_by_pid,
):
    """
    Construye la lista de Tendencias del Día (todos los props 2-Way disponibles en el caché activo)
    con 0 créditos de API extra.
    """
    if not odds_games_parsed or df_all_logs.empty or "PLAYER_ID" not in df_all_logs.columns:
        return pd.DataFrame()

    logs_by_pid = {int(pid): grp.reset_index(drop=True) for pid, grp in df_all_logs.groupby("PLAYER_ID")}
    merged_hist_cache = {}
    rows = []

    for g_obj in odds_games_parsed:
        props_g = []
        if g_obj.get("provider") == "SportsGameOdds":
            props_g = parse_sgo_player_props(g_obj["_raw_sgo"])
        elif g_obj.get("provider") == "PropLine":
            props_g = parse_propline_player_props(g_obj["_raw_propline"])
        else:
            c_ev = load_disk_cache(f"cache_props_{g_obj['id']}.json")
            if c_ev:
                props_g = parse_odds_player_props(c_ev["data"])

        if not props_g:
            continue

        commence_utc = g_obj.get("commence_time") or g_obj.get("commence")
        game_date_et = utc_to_nba_date(commence_utc)
        home_full = g_obj["home"]
        away_full = g_obj["away"]

        # Conservar únicamente la línea PRINCIPAL 2-Way por cada (jugador, stat)
        # (la más cercana a 50/50 no-vig, evitando alt-lines repetidas sin excluir cuotas como 1.65 o 2.40)
        main_props_by_key = {}
        for prop in props_g:
            if not prop.get("is_two_way"):
                continue
            ov_p, un_p = float(prop.get("over", 0.0)), float(prop.get("under", 0.0))
            if ov_p <= 1.01 or un_p <= 1.01:
                continue
            p_key = (normalize_name(prop["player"]), prop["stat"])
            nv_o = float(prop.get("novig_over", 0.5) or 0.5)
            rank_tuple = (abs(nv_o - 0.50), -int(prop.get("books_seen", 1)))
            if p_key not in main_props_by_key or rank_tuple < main_props_by_key[p_key][0]:
                main_props_by_key[p_key] = (rank_tuple, prop)

        for _, prop in main_props_by_key.values():
            matched_name = match_nba_player(prop["player"], norm_players_map)
            if not matched_name:
                continue
            pid = int(all_players[matched_name])
            df_p = logs_by_pid.get(pid)
            if df_p is None or len(df_p) < 4:
                continue

            if pid not in merged_hist_cache:
                extra_h = hist_logs_by_pid.get(pid)
                if extra_h is not None and not extra_h.empty:
                    comb_h = pd.concat([extra_h, df_p], ignore_index=True)
                    if "GAME_ID" in comb_h.columns:
                        comb_h = comb_h.drop_duplicates(subset=["GAME_ID"], keep="last")
                    elif "GAME_DATE_DT" in comb_h.columns:
                        comb_h = comb_h.drop_duplicates(subset=["GAME_DATE_DT"], keep="last")
                else:
                    comb_h = df_p
                merged_hist_cache[pid] = comb_h.sort_values("GAME_DATE_DT").reset_index(drop=True)

            salud_badge, _ = get_player_injury_badge(matched_name, player_inj_map)
            res = evaluar_prop_pro(
                df_p, prop["stat"], prop["line"], prop["over"], prop["under"],
                bankroll, kelly_frac, df_teams, abbr_to_full,
                home_team=home_full, away_team=away_full,
                ml_engine=ml_engine, usar_modelo_ml=usar_modelo_ml,
                premerged_ml_hist=merged_hist_cache[pid],
                max_stake=max_stake_val, flat_unit=flat_unit_val,
                novig_over=prop.get("novig_over"),
            )
            lado = res["lado"]
            if lado not in ("OVER", "UNDER"):
                continue
            cuota_pick = float(res["cuota_pick"])
            best_book = prop["over_book"] if lado == "OVER" else prop["under_book"]
            if cuota_pick <= 1.01 or best_book == "N/A":
                continue

            stat = prop["stat"]
            line = float(prop["line"])
            df_l15 = df_p.head(15)
            n_l15 = len(df_l15)
            media_l15 = float(df_l15[stat].mean()) if n_l15 > 0 else 0.0
            hits_l15_over = int((df_l15[stat] > line).sum())
            hits_l15_under = int((df_l15[stat] < line).sum())
            hit_l15_over_pct = round((hits_l15_over / n_l15) * 100.0, 1) if n_l15 > 0 else 0.0
            hit_l15_under_pct = round((hits_l15_under / n_l15) * 100.0, 1) if n_l15 > 0 else 0.0
            hits_l15 = hits_l15_over if lado == "OVER" else hits_l15_under
            hit_l15_pct = hit_l15_over_pct if lado == "OVER" else hit_l15_under_pct

            p_abbr = str(df_p.iloc[0]["MATCHUP"]).split()[0]
            p_team_full = abbr_to_full.get(p_abbr, "")
            if p_team_full and (p_team_full == home_full or p_team_full.split()[-1].lower() in home_full.lower()):
                cond_p = "Local"
                opp_full = away_full
            elif p_team_full and (p_team_full == away_full or p_team_full.split()[-1].lower() in away_full.lower()):
                cond_p = "Visitante"
                opp_full = home_full
            else:
                cond_p = "Local"
                opp_full = away_full
            opp_abbr = full_to_abbr.get(opp_full, opp_full.split()[-1][:3].upper())
            partido_lbl = f"{p_abbr} vs {opp_abbr}" if cond_p == "Local" else f"{p_abbr} @ {opp_abbr}"

            prob_over_pct = round(float(res["prob_over"]) * 100.0, 1)
            prob_under_pct = round(float(res["prob_under"]) * 100.0, 1)
            prob_over_t4_pct = round(float(res["prob_over_t4"]) * 100.0, 1)
            prob_under_t4_pct = round(float(res["prob_under_t4"]) * 100.0, 1)
            hit_l10_over_pct = round(float(res["hit_l10_over"]) * 100.0, 0)
            hit_l10_under_pct = round((1.0 - float(res["hit_l10_over"])) * 100.0, 0)
            ev_over_t4 = round(float(res["ev_over"]), 1)
            ev_under_t4 = round(float(res["ev_under"]), 1)
            score_over = calcular_score_quant(res["ev_over"], hit_l10_over_pct, prob_over_t4_pct, res["std_min"], salud_badge)
            score_under = calcular_score_quant(res["ev_under"], hit_l10_under_pct, prob_under_t4_pct, res["std_min"], salud_badge)

            prob_model_pct = prob_over_pct if lado == "OVER" else prob_under_pct
            ev_pick_t4 = ev_over_t4 if lado == "OVER" else ev_under_t4
            score_q = score_over if lado == "OVER" else score_under
            pick_arrow = "▲" if lado == "OVER" else "▼"
            in_opt_band = "🎯" if (58.0 <= prob_model_pct <= 72.0 and ev_pick_t4 > 0.0) else ""

            rows.append({
                "Foto": f"https://cdn.nba.com/headshots/nba/latest/260x190/{pid}.png",
                "Jugador": matched_name,
                "Partido": partido_lbl,
                "Pick": f"{pick_arrow} {lado} {line:.1f} {stat}",
                "Banda": in_opt_band,
                "Prop": stat,
                "Lado": lado,
                "Línea": line,
                "Cuota": round(cuota_pick, 2),
                "Media L15": round(media_l15, 1),
                "% Acierto L15": hit_l15_pct,
                "Proy Ridge": round(float(res["proj"]), 1),
                "EV Real (T4)": ev_pick_t4,
                "Prob Modelo %": prob_model_pct,
                "Score": score_q,
                "Salud": salud_badge,
                "Casa": best_book,
                "_pid": pid,
                "_p_abbr": p_abbr,
                "_p_team_full": p_team_full,
                "_opp_abbr": opp_abbr,
                "_opp_full": opp_full,
                "_condicion": cond_p,
                "_over_odds": float(prop["over"]),
                "_under_odds": float(prop["under"]),
                "_over_book": prop["over_book"],
                "_under_book": prop["under_book"],
                "_novig_over": prop.get("novig_over"),
                "_home_team": home_full,
                "_away_team": away_full,
                "_commence_time_utc": commence_utc,
                "_game_date": game_date_et,
                "_hits_l15": hits_l15,
                "_hits_l15_over": hits_l15_over,
                "_hits_l15_under": hits_l15_under,
                "_hit_l15_over": hit_l15_over_pct,
                "_hit_l15_under": hit_l15_under_pct,
                "_ev_over_t4": ev_over_t4,
                "_ev_under_t4": ev_under_t4,
                "_prob_over_pct": prob_over_pct,
                "_prob_under_pct": prob_under_pct,
                "_score_over": score_over,
                "_score_under": score_under,
                "_n_l15": n_l15,
            })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def render_prop_dark_card(
    player_name,
    player_id,
    team_full,
    team_abbr,
    team_id,
    opp_full,
    opp_abbr,
    opp_id,
    condicion,
    position,
    stat_col,
    lado,
    linea,
    cuota_pick,
    book_name,
    media_l15,
    hits_l15,
    n_l15,
    res,
    usar_modelo_ml,
    df_p=None,
    game_date_str=None,
):
    """Tarjeta flagship estilo props.cash con foto HD, escudos, tendencia L15/L10 + racha visual y píldoras KPI."""
    p_name_esc = html_escape(str(player_name or "")).upper()
    team_esc = html_escape(str(team_full or team_abbr or "NBA"))
    pos_txt = f" · {html_escape(str(position))}" if position else ""
    sep_match = "vs" if condicion == "Local" else "@"
    opp_disp = html_escape(str(opp_abbr or opp_full or "Rival"))
    team_abbr_esc = html_escape(str(team_abbr or "NBA"))
    book_esc = html_escape(str(book_name or "Mercado"))
    prop_sub = STAT_LABELS_ES.get(stat_col, stat_col)
    date_tag = f" · {html_escape(str(game_date_str)[5:])}" if game_date_str and len(str(game_date_str)) >= 10 else ""

    hit_pct = (hits_l15 / n_l15 * 100.0) if n_l15 > 0 else 0.0
    diff_media = media_l15 - linea
    fav_media = (diff_media > 0) if lado == "OVER" else (diff_media < 0)
    arrow_char = "▲" if diff_media >= 0 else "▼"
    arrow_color = "#22c55e" if fav_media else "#ef4444"
    arrow_html = f'<span style="color:{arrow_color};font-weight:900;margin-left:4px;">{arrow_char}</span>'

    # Promedio temporada + L10 + L5 + secuencia visual L15 (orden cronológico izq -> der)
    avg_season = float(df_p[stat_col].mean()) if (df_p is not None and not df_p.empty and stat_col in df_p.columns) else media_l15
    streak_chips = []
    hit_l10_txt = ""
    hit_l5_txt = ""
    if df_p is not None and not df_p.empty and stat_col in df_p.columns:
        df_10 = df_p.head(10)
        df_5 = df_p.head(5)
        h10 = int((df_10[stat_col] > linea).sum()) if lado == "OVER" else int((df_10[stat_col] < linea).sum())
        h5 = int((df_5[stat_col] > linea).sum()) if lado == "OVER" else int((df_5[stat_col] < linea).sum())
        hit_l10_txt = f"L10: {h10}/{len(df_10)} ({h10/max(1,len(df_10))*100:.0f}%)"
        hit_l5_txt = f"L5: {h5}/{len(df_5)} ({h5/max(1,len(df_5))*100:.0f}%)"

        df_seq = df_p.head(15).iloc[::-1]
        for _, g_r in df_seq.iterrows():
            v_g = float(g_r[stat_col])
            dt_g = g_r.get("GAME_DATE_DT")
            d_s = dt_g.strftime("%d/%m") if pd.notna(dt_g) else str(g_r.get("GAME_DATE", ""))[:5]
            opp_g = str(g_r.get("OPP_ABBR", ""))
            v_lbl = f"{int(v_g)}" if v_g.is_integer() else f"{v_g:.1f}"
            if v_g == linea:
                bg_c, fg_c, bd_c = "rgba(148,163,184,0.18)", "#cbd5e1", "rgba(148,163,184,0.35)"
            elif (lado == "OVER" and v_g > linea) or (lado == "UNDER" and v_g < linea):
                bg_c, fg_c, bd_c = "rgba(34,197,94,0.20)", "#22c55e", "rgba(34,197,94,0.42)"
            else:
                bg_c, fg_c, bd_c = "rgba(239,68,68,0.18)", "#ef4444", "rgba(239,68,68,0.40)"
            streak_chips.append(
                f'<span class="pc-streak-chip" title="{html_escape(d_s)} vs {html_escape(opp_g)}: {v_lbl} {html_escape(stat_col)}" '
                f'style="background:{bg_c};color:{fg_c};border:1px solid {bd_c};">{v_lbl}</span>'
            )

    hit_color = "#22c55e" if hit_pct >= 65 else ("#f59e0b" if hit_pct >= 50 else "#ef4444")
    ev_val = float(res["ev_pick"])
    ev_color = "#22c55e" if ev_val > 0 else "#ef4444"
    prob_mod_pct = float(res["prob_model_pick"]) * 100.0
    prob_t4_pct = float(res["prob_t4_pick"]) * 100.0
    proj_lbl = "PROY. RIDGE" if usar_modelo_ml else "PROY. HEUR."
    stake_v = float(res.get("stake_over", 0.0) if lado == "OVER" else res.get("stake_under", 0.0))

    initials = html_escape("".join([w[0] for w in str(player_name or "NB").split()[:2]]).upper() or "NB")
    img_primary = f"https://ak-static.cms.nba.com/wp-content/uploads/headshots/nba/latest/260x190/{int(player_id)}.png" if player_id else ""
    img_fallback = f"https://cdn.nba.com/headshots/nba/latest/260x190/{int(player_id)}.png" if player_id else ""
    logo_self = (
        f'<img src="https://cdn.nba.com/logos/nba/{int(team_id)}/global/L/logo.svg" '
        f'style="width:24px;height:24px;object-fit:contain;" onerror="this.style.display=\'none\'">'
        if team_id else ""
    )
    logo_opp = (
        f'<img src="https://cdn.nba.com/logos/nba/{int(opp_id)}/global/L/logo.svg" '
        f'style="width:24px;height:24px;object-fit:contain;" onerror="this.style.display=\'none\'">'
        if opp_id else ""
    )

    badges_extra = []
    if 58.0 <= prob_mod_pct <= 72.0 and ev_val > 0.0:
        badges_extra.append('<span class="pc-pill pc-pill-green">🎯 BANDA 58–72%</span>')
    if prob_mod_pct > 72.0:
        badges_extra.append('<span class="pc-pill pc-pill-amber">⚠️ &gt;72%: revisar bajas/titulares</span>')

    side_pill_cls = "pc-pill-green" if lado == "OVER" else "pc-pill-cyan"
    side_arrow_sym = "▲" if lado == "OVER" else "▼"
    streak_html = "".join(streak_chips) if streak_chips else '<span style="color:#64748b;font-size:0.75rem;">Sin secuencia reciente</span>'

    card_html = f"""
    <div class="pc-hero-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap;">
        <div style="display:flex;align-items:center;gap:14px;min-width:250px;flex:1;">
          <div class="pc-avatar-lg">
            <img src="{img_primary}" alt="{p_name_esc}"
                 onerror="if(!this.dataset.fb){{this.dataset.fb=1;this.src='{img_fallback}';}}else{{this.style.display='none';this.nextElementSibling.style.display='flex';}}">
            <div style="display:none;width:100%;height:100%;align-items:center;justify-content:center;font-size:1.4rem;font-weight:800;color:#94a3b8;">{initials}</div>
          </div>
          <div style="min-width:0;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <span style="font-size:1.52rem;font-weight:900;letter-spacing:0.015em;color:#f8fafc;line-height:1.1;">{p_name_esc}</span>
              <span class="pc-pill {side_pill_cls}">{side_arrow_sym} {lado} {linea:.1f} {html_escape(stat_col)}</span>
              {"".join(badges_extra)}
            </div>
            <div style="color:#94a3b8;font-size:0.83rem;font-weight:600;margin-top:4px;">{team_esc}{pos_txt} · {html_escape(prop_sub)}</div>
            <div style="display:flex;align-items:center;gap:7px;margin-top:7px;color:#e2e8f0;font-size:0.86rem;font-weight:700;">
              {logo_self}<span>{team_abbr_esc}</span>
              <span style="color:#64748b;font-weight:600;">{sep_match}</span>
              <span>{opp_disp}</span>{logo_opp}
              <span style="color:#64748b;font-size:0.76rem;font-weight:500;">({html_escape(condicion)}{date_tag})</span>
            </div>
          </div>
        </div>
        <div style="text-align:right;flex-shrink:0;">
          <div class="pc-kpi-lbl">CUOTA ({book_esc})</div>
          <div class="pc-num" style="font-size:1.65rem;font-weight:900;color:#38bdf8;line-height:1.1;">{cuota_pick:.2f}</div>
          <div class="pc-num" style="font-size:0.82rem;font-weight:800;color:{ev_color};margin-top:2px;">EV T4 {ev_val:+.1f}%</div>
        </div>
      </div>

      <div class="pc-trend-box">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <div style="display:flex;align-items:baseline;gap:8px;">
            <span class="pc-num" style="font-size:1.28rem;font-weight:900;color:{hit_color};">{hit_pct:.0f}%</span>
            <span class="pc-num" style="color:#e2e8f0;font-size:0.85rem;font-weight:700;">· {hits_l15}/{n_l15} aciertos L15 ({lado} {linea:.1f})</span>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <span class="pc-pill pc-pill-slate">{html_escape(hit_l10_txt)}</span>
            <span class="pc-pill pc-pill-slate">{html_escape(hit_l5_txt)}</span>
          </div>
        </div>
        <div class="pc-hitbar-track">
          <div class="pc-hitbar-fill" style="width:{min(100.0, max(0.0, hit_pct)):.1f}%;background:{hit_color};"></div>
        </div>
        <div class="pc-streak-row">{streak_html}</div>
      </div>

      <div class="pc-sub-grid pc-cols-6">
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">PROM. L15 / TEMP</div>
          <div class="pc-kpi-val">{media_l15:.1f}{arrow_html}</div>
          <div class="pc-kpi-sub">Temp {avg_season:.1f} · {diff_media:+.1f} vs línea</div>
        </div>
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">{proj_lbl}</div>
          <div class="pc-kpi-val" style="color:#38bdf8;">{res['proj']:.1f}</div>
          <div class="pc-kpi-sub">{html_escape(str(res.get('dist_name', '')))}</div>
        </div>
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">CUOTA</div>
          <div class="pc-kpi-val" style="color:#38bdf8;">{cuota_pick:.2f}</div>
          <div class="pc-kpi-sub">{book_esc}</div>
        </div>
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">PROB. T4</div>
          <div class="pc-kpi-val">{prob_t4_pct:.1f}%</div>
          <div class="pc-kpi-sub">Modelo: {prob_mod_pct:.1f}%</div>
        </div>
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">EV REAL (T4)</div>
          <div class="pc-kpi-val" style="color:{ev_color};">{ev_val:+.1f}%</div>
          <div class="pc-kpi-sub">Stake sugerido: {stake_v:.1f}</div>
        </div>
        <div class="pc-kpi-tile">
          <div class="pc-kpi-lbl">RIVAL / MIN L5</div>
          <div class="pc-kpi-val">{opp_disp} · {res['min_l5']:.0f}m</div>
          <div class="pc-kpi-sub">{html_escape(str(res.get('matchup_txt', '')))}</div>
        </div>
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def render_scanner_top3_cards(df_top3):
    """Renderiza hasta 3 tarjetas compactas estilo props.cash para los mejores picks del Escáner."""
    if df_top3 is None or df_top3.empty:
        return
    cards = []
    for _, row in df_top3.iterrows():
        pid = int(row.get("_player_id") or 0)
        p_name = str(row.get("Jugador", ""))
        pick_txt = str(row.get("Pick", ""))
        cuota = float(row.get("Cuota", 0.0))
        proy = float(row.get("Proy.", 0.0))
        p_mod = float(row.get("Prob Modelo %", 50.0))
        p_t4 = float(row.get("Prob T4 %", 50.0))
        ev_v = float(row.get("EV %", 0.0))
        hit10 = float(row.get("Hit L10 %", 50.0))
        book = html_escape(str(row.get("Mejor Casa", "")))
        grado = html_escape(str(row.get("Grado", "")))
        matchup = html_escape(str(row.get("Matchup", "")))
        in_band = (58.0 <= p_mod <= 72.0 and ev_v > 0.0)
        ev_col = "#22c55e" if ev_v > 0 else "#ef4444"
        hit_col = "#22c55e" if hit10 >= 65 else ("#f59e0b" if hit10 >= 50 else "#ef4444")
        initials = html_escape("".join([w[0] for w in p_name.split()[:2]]).upper() or "NB")
        img1 = f"https://ak-static.cms.nba.com/wp-content/uploads/headshots/nba/latest/260x190/{pid}.png" if pid else ""
        img2 = f"https://cdn.nba.com/headshots/nba/latest/260x190/{pid}.png" if pid else ""
        band_tag = '<span class="pc-pill pc-pill-green">🎯 58–72%</span>' if in_band else ""

        cards.append(
            f'<div class="pc-mini-card" style="border-top:2px solid {ev_col};">'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">'
            f'    <div style="display:flex;align-items:center;gap:10px;min-width:0;">'
            f'      <div class="pc-avatar-sm">'
            f'        <img src="{img1}" alt="{initials}" onerror="if(!this.dataset.fb){{this.dataset.fb=1;this.src=\'{img2}\';}}else{{this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';}}">'
            f'        <div style="display:none;width:100%;height:100%;align-items:center;justify-content:center;font-weight:800;color:#94a3b8;">{initials}</div>'
            f'      </div>'
            f'      <div style="min-width:0;">'
            f'        <div style="color:#f8fafc;font-weight:800;font-size:0.95rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{html_escape(p_name)}</div>'
            f'        <div style="color:#38bdf8;font-weight:700;font-size:0.80rem;">{html_escape(pick_txt)} · {book}</div>'
            f'      </div>'
            f'    </div>'
            f'    <div style="text-align:right;flex-shrink:0;">'
            f'      <span class="pc-pill pc-pill-slate">{grado}</span>'
            f'    </div>'
            f'  </div>'
            f'  <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.72rem;color:#94a3b8;">'
            f'    <span>Hit L10: <strong class="pc-num" style="color:{hit_col};">{hit10:.0f}%</strong> · {matchup}</span>'
            f'    {band_tag}'
            f'  </div>'
            f'  <div class="pc-hitbar-track" style="margin:0;">'
            f'    <div class="pc-hitbar-fill" style="width:{min(100.0, max(0.0, hit10)):.0f}%;background:{hit_col};"></div>'
            f'  </div>'
            f'  <div class="pc-sub-grid pc-cols-4" style="gap:6px;">'
            f'    <div class="pc-kpi-tile" style="padding:6px 8px;"><div class="pc-kpi-lbl">CUOTA</div><div class="pc-kpi-val" style="font-size:0.96rem;color:#38bdf8;">{cuota:.2f}</div></div>'
            f'    <div class="pc-kpi-tile" style="padding:6px 8px;"><div class="pc-kpi-lbl">PROY.</div><div class="pc-kpi-val" style="font-size:0.96rem;">{proy:.1f}</div></div>'
            f'    <div class="pc-kpi-tile" style="padding:6px 8px;"><div class="pc-kpi-lbl">PROB T4</div><div class="pc-kpi-val" style="font-size:0.96rem;">{p_t4:.1f}%</div></div>'
            f'    <div class="pc-kpi-tile" style="padding:6px 8px;"><div class="pc-kpi-lbl">EV %</div><div class="pc-kpi-val" style="font-size:0.96rem;color:{ev_col};">{ev_v:+.1f}%</div></div>'
            f'  </div>'
            f'</div>'
        )
    st.markdown(f'<div class="pc-sub-grid pc-cols-3" style="margin-bottom:12px;">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_top_pick_card_html(idx, r, full_to_team_id):
    """Renderiza una tarjeta limpia props.cash para cada pick destacado de Top Picks del Día."""
    is_prop = (r["Tipo"] == "Player Prop")
    ent_lbl = str(r["Entidad"]) if is_prop else str(r["Partido"])
    pick_lbl = str(r["Pick"])
    cuota = float(r["Cuota"])
    proy = str(r["Proyección"])
    p_mod = float(r.get("Prob Modelo %", r["Prob. %"]))
    p_t4 = float(r.get("Prob T4 %", r["Prob. %"]))
    ev_v = float(r["EV %"])
    score_v = float(r["Score"])
    stake_v = float(r["Stake Kelly"])
    book = html_escape(str(r["Mejor Casa"]))
    grado = html_escape(str(r["Grado"]))
    matchup = html_escape(str(r["Matchup"]))
    casas_n = int(r.get("Casas", 1))
    alerta = str(r.get("Alerta", "OK"))
    ev_col = "#22c55e" if ev_v > 0 else "#ef4444"
    in_band = (58.0 <= p_mod <= 72.0 and ev_v > 0.0)

    initials = html_escape("".join([w[0] for w in ent_lbl.split()[:2]]).upper() or "NB")
    if is_prop and pd.notna(r.get("_player_id")) and int(r.get("_player_id") or 0) > 0:
        pid = int(r["_player_id"])
        img1 = f"https://ak-static.cms.nba.com/wp-content/uploads/headshots/nba/latest/260x190/{pid}.png"
        img2 = f"https://cdn.nba.com/headshots/nba/latest/260x190/{pid}.png"
        avatar = (
            f'<div class="pc-avatar-sm">'
            f'<img src="{img1}" alt="{initials}" onerror="if(!this.dataset.fb){{this.dataset.fb=1;this.src=\'{img2}\';}}else{{this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';}}">'
            f'<div style="display:none;width:100%;height:100%;align-items:center;justify-content:center;font-weight:800;color:#94a3b8;">{initials}</div>'
            f'</div>'
        )
    else:
        tid = full_to_team_id.get(str(r.get("_team_home", ""))) or full_to_team_id.get(str(r.get("_team_away", "")))
        if tid:
            avatar = (
                f'<div class="pc-avatar-sm">'
                f'<img src="https://cdn.nba.com/logos/nba/{int(tid)}/global/L/logo.svg" style="width:34px;height:34px;object-fit:contain;" '
                f'onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'flex\';">'
                f'<div style="display:none;width:100%;height:100%;align-items:center;justify-content:center;font-weight:800;color:#94a3b8;">{initials}</div>'
                f'</div>'
            )
        else:
            avatar = f'<div class="pc-avatar-sm"><div style="font-weight:800;color:#94a3b8;">{initials}</div></div>'

    badges = [f'<span class="pc-pill pc-pill-slate">#{idx+1} {grado}</span>']
    if in_band:
        badges.append('<span class="pc-pill pc-pill-green">🎯 BANDA 58–72%</span>')
    if alerta != "OK":
        badges.append(f'<span class="pc-pill pc-pill-amber">{html_escape(alerta)}</span>')

    html_card = f"""
    <div style="display:flex;flex-direction:column;gap:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div style="display:flex;align-items:center;gap:10px;min-width:200px;">
          {avatar}
          <div>
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <span style="color:#f8fafc;font-size:1.02rem;font-weight:800;">{html_escape(ent_lbl)}</span>
              {"".join(badges)}
            </div>
            <div style="margin-top:2px;font-size:0.83rem;">
              <span style="color:#38bdf8;font-weight:800;">{html_escape(pick_lbl)}</span>
              <span style="color:#94a3b8;"> · {html_escape(str(r['Partido']))} · {matchup} · {casas_n} casas</span>
            </div>
          </div>
        </div>
      </div>
      <div class="pc-sub-grid pc-cols-5" style="gap:7px;">
        <div class="pc-kpi-tile" style="padding:7px 10px;"><div class="pc-kpi-lbl">CUOTA ({book})</div><div class="pc-kpi-val" style="font-size:1.04rem;color:#38bdf8;">{cuota:.2f}</div></div>
        <div class="pc-kpi-tile" style="padding:7px 10px;"><div class="pc-kpi-lbl">PROYECCIÓN</div><div class="pc-kpi-val" style="font-size:1.04rem;">{html_escape(proy)}</div></div>
        <div class="pc-kpi-tile" style="padding:7px 10px;"><div class="pc-kpi-lbl">PROB. T4 / MOD</div><div class="pc-kpi-val" style="font-size:1.04rem;">{p_t4:.1f}%</div><div class="pc-kpi-sub">Mod {p_mod:.1f}%</div></div>
        <div class="pc-kpi-tile" style="padding:7px 10px;"><div class="pc-kpi-lbl">EV REAL (T4)</div><div class="pc-kpi-val" style="font-size:1.04rem;color:{ev_col};">{ev_v:+.1f}%</div><div class="pc-kpi-sub">Score {score_v:.0f}/100</div></div>
        <div class="pc-kpi-tile" style="padding:7px 10px;"><div class="pc-kpi-lbl">STAKE</div><div class="pc-kpi-val" style="font-size:1.04rem;">{stake_v:.1f}</div><div class="pc-kpi-sub">Hit L10: {int(r['Hit L10 %'])}%</div></div>
      </div>
    </div>
    """
    return html_card


def build_l15_prop_chart(df_p, stat_col, linea, lado, proj, n_games=15):
    """Gráfico de barras L15 estilo PropAnalytix/Outlier con badge blanco de línea en el eje Y."""
    df_chart = df_p.head(n_games).iloc[::-1].copy().reset_index(drop=True)
    vals = df_chart[stat_col].astype(float).tolist()
    mins = df_chart["MIN_NUM"].astype(float).tolist() if "MIN_NUM" in df_chart.columns else [0.0] * len(df_chart)

    x_idx = list(range(len(df_chart)))
    x_labels = []
    hover_texts = []
    for i, r in df_chart.iterrows():
        dt_val = r.get("GAME_DATE_DT")
        d_short = dt_val.strftime("%d/%m") if pd.notna(dt_val) else str(r.get("GAME_DATE", ""))[:5]
        opp_a = str(r.get("OPP_ABBR", ""))
        x_labels.append(f"{d_short}<br>{opp_a}")
        hit_ok = (vals[i] > linea) if lado == "OVER" else (vals[i] < linea)
        st_lbl = "ACIERTO" if hit_ok else ("PUSH" if vals[i] == linea else "FALLO")
        hover_texts.append(
            f"<b>{d_short} · {r.get('MATCHUP', '')}</b><br>"
            f"{stat_col}: <b>{vals[i]:.0f}</b> (Línea {linea:.1f} · {lado}: {st_lbl})<br>"
            f"Minutos: {mins[i]:.1f}m"
        )

    bar_colors = []
    for v in vals:
        if v == linea:
            bar_colors.append("#94a3b8")
        elif (lado == "OVER" and v > linea) or (lado == "UNDER" and v < linea):
            bar_colors.append("#22c55e")
        else:
            bar_colors.append("#ef4444")

    text_vals = [f"{int(v)}" if float(v).is_integer() else f"{v:.1f}" for v in vals]
    y_max = max(max(vals) if vals else linea, linea, proj) * 1.18 + 1.0

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_idx,
        y=vals,
        marker=dict(color=bar_colors, line=dict(width=0)),
        text=text_vals,
        textposition="outside",
        textfont=dict(color="#f8fafc", size=12, family="Arial Black, sans-serif"),
        hovertext=hover_texts,
        hoverinfo="text",
        name=stat_col,
    ))

    # Línea punteada blanca horizontal en la línea exacta
    fig.add_shape(
        type="line",
        xref="paper",
        x0=0,
        x1=1,
        yref="y",
        y0=linea,
        y1=linea,
        line=dict(color="rgba(255,255,255,0.90)", width=2, dash="dot"),
    )
    # Etiqueta/badge blanca a la izquierda sobre el eje Y
    fig.add_annotation(
        xref="paper",
        x=0,
        xanchor="right",
        xshift=-6,
        yref="y",
        y=linea,
        text=f"<b>{linea:.1f}</b>",
        showarrow=False,
        bgcolor="#ffffff",
        bordercolor="#ffffff",
        borderwidth=2,
        borderpad=4,
        font=dict(color="#111827", size=12),
    )
    # Referencia sutil de proyección Ridge
    fig.add_shape(
        type="line",
        xref="paper",
        x0=0,
        x1=1,
        yref="y",
        y0=proj,
        y1=proj,
        line=dict(color="rgba(56,189,248,0.45)", width=1.5, dash="dash"),
    )
    fig.add_annotation(
        xref="paper",
        x=1.0,
        xanchor="right",
        yref="y",
        y=proj,
        yshift=10,
        text=f"Proy {proj:.1f}",
        showarrow=False,
        font=dict(color="#38bdf8", size=11),
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#131822",
        plot_bgcolor="#131822",
        height=360,
        margin=dict(l=54, r=18, t=26, b=46),
        showlegend=False,
        bargap=0.28,
        xaxis=dict(
            tickmode="array",
            tickvals=x_idx,
            ticktext=x_labels,
            tickfont=dict(color="#cbd5e1", size=11),
            showgrid=False,
            zeroline=False,
        ),
        yaxis=dict(
            range=[0, y_max],
            gridcolor="rgba(148,163,184,0.12)",
            tickfont=dict(color="#94a3b8", size=11),
            zeroline=False,
        ),
    )
    return fig

# ==========================================================
# SIDEBAR GLOBAL
# ==========================================================
st.sidebar.title("⚙️ Configuración Quant v3.3")
st.sidebar.caption("💾 Modo Local (SQLite: apuestas_nba.db)")

season_sel = st.sidebar.selectbox("📅 Temporada NBA", ["2026-27", "2025-26", "2024-25"], index=0)
motor_modelo = st.sidebar.radio(
    "🧠 Motor de Proyección",
    ["Ridge + Platt (Nuevo)", "Heurístico v3.3 (Anterior)"],
    index=0,
    help="Ridge + Platt usa el modelo calibrado sin sklearn (defensa rival + NegBin/Normal + Platt)."
)
usar_modelo_ml = (motor_modelo == "Ridge + Platt (Nuevo)")
if usar_modelo_ml:
    _eng_exists, _eng_path, _eng_mtime = get_saved_engine_disk_status(season_sel)
    if _eng_exists:
        _eng_dt_txt = datetime.fromtimestamp(_eng_mtime).strftime("%Y-%m-%d %H:%M")
        st.sidebar.caption(f"⚡ Caché disco listo: `{_eng_path.name}` ({_eng_dt_txt})")
    else:
        st.sidebar.caption("⏳ Sin .pkl aún: se entrenará al abrir una pestaña de proyección.")

    if st.sidebar.button(
        "🔄 Reentrenar Motor Ridge + Platt",
        width="stretch",
        help="Reentrena el motor con los gamelogs locales de data/cache/nba/ y actualiza el .pkl en disco (0 créditos API).",
    ):
        _t_tr0 = time.perf_counter()
        with st.sidebar.status("Reentrenando Ridge + Platt con gamelogs locales...", expanded=False):
            _df_t_re = get_league_team_metrics(season_sel)
            _new_eng = LivePropEngine.load_or_train(
                season=season_sel,
                df_teams=_df_t_re if not _df_t_re.empty else None,
                cache_dir=Path("data/cache/nba"),
                save_dir=ENGINE_PERSIST_DIR,
                force_retrain=True,
                auto_retrain_on_stale=False,
            )
            get_cached_ml_engine.clear()
            get_cached_historical_logs_by_pid.clear()
            st.session_state.pop("tab3_trends_sig", None)
            st.session_state.pop("_ml_teams_synced_sig", None)
            try:
                if TAB3_TRENDS_DISK_CACHE.exists():
                    TAB3_TRENDS_DISK_CACHE.unlink()
            except Exception:
                pass
        _dt_tr = time.perf_counter() - _t_tr0
        st.sidebar.success(
            f"✅ Motor reentrenado en {_dt_tr:.1f}s (gamelogs hasta {_new_eng.max_train_game_date or 'hoy'})."
        )

    if st.sidebar.button(
        "📥 Actualizar Stats NBA.com (gratis)",
        width="stretch",
        help="Refresca los parquets locales de jugadores y equipos desde stats.nba.com (0 créditos de API de cuotas).",
    ):
        with st.sidebar.status("Descargando stats recientes de NBA.com...", expanded=False):
            get_league_team_metrics.clear()
            get_team_gamelogs.clear()
            get_all_season_player_gamelogs.clear()
            get_cached_historical_logs_by_pid.clear()
            _ = get_league_team_metrics(season_sel, force_refresh=True)
            _ = get_team_gamelogs(season_sel, force_refresh=True)
            _ = get_all_season_player_gamelogs(season_sel, force_refresh=True)
            st.session_state.pop("tab3_trends_sig", None)
        st.sidebar.success("✅ Parquets de NBA.com actualizados en disco.")
auto_guardar_preds = st.sidebar.checkbox(
    "📝 Guardar predicciones reales al escanear",
    value=True,
    help="Guarda automáticamente las líneas evaluadas en predicciones_reales (SQLite) sin llamadas extra a APIs de cuotas."
)
if "api_key_propline" not in st.session_state:
    st.session_state["api_key_propline"] = DEFAULT_PROPLINE_API_KEY
if "api_key_odds" not in st.session_state:
    st.session_state["api_key_odds"] = DEFAULT_ODDS_API_KEY
if "api_key_sgo" not in st.session_state:
    st.session_state["api_key_sgo"] = DEFAULT_SGO_API_KEY

proveedor_api = st.sidebar.radio(
    "📡 Proveedor de Cuotas",
    ["PropLine", "SportsGameOdds", "The Odds API"],
    index=0,
    help="PropLine (por defecto, 1,000 req/día gratis) y SportsGameOdds traen cartelera + todos los props en 1 solo llamado. The Odds API usa créditos por mercado."
)
if proveedor_api == "PropLine":
    api_key = st.sidebar.text_input(
        "🔑 API Key (PropLine)",
        type="password",
        key="api_key_propline",
        help="Precargada automáticamente desde .env (PROPLINE_API_KEY). Solo se usa al pulsar Actualizar."
    ).strip()
elif proveedor_api == "The Odds API":
    api_key = st.sidebar.text_input(
        "🔑 API Key (The Odds API)",
        type="password",
        key="api_key_odds",
        help="Precargada automáticamente desde .env (ODDS_API_KEY). Solo se usa al pulsar Actualizar."
    ).strip()
else:
    api_key = st.sidebar.text_input(
        "🔑 API Key (SportsGameOdds)",
        type="password",
        key="api_key_sgo",
        help="Precargada automáticamente desde .env (SGO_API_KEY). Solo se usa al pulsar Actualizar."
    ).strip()

bankroll = st.sidebar.number_input("💰 Bankroll Actual (Bs / USD)", min_value=10.0, value=200.0, step=10.0)
unidad_pct = st.sidebar.slider("Valor de 1 Unidad (% del Bankroll)", 0.5, 5.0, 2.0, 0.5)
unidad_val = bankroll * (unidad_pct / 100.0)
modo_stake = st.sidebar.radio(
    "⚖️ Gestión de Stake",
    ["Unidad Fija (1U)", "Kelly con Tope"],
    index=0,
    help="Unidad Fija apuesta siempre 1U por pick +EV. Kelly con Tope ajusta según EV respetando el tope máximo."
)
max_stake_u = st.sidebar.number_input(
    "🛡️ Máx. Stake por apuesta (U)",
    min_value=0.5, max_value=5.0, value=2.0, step=0.5,
    help="Tope duro de protección (por defecto 2.0 U = 4% del bankroll con 1U = 2%)."
)
max_stake_val = max_stake_u * unidad_val
flat_unit_val = unidad_val if modo_stake == "Unidad Fija (1U)" else None
kelly_frac = st.sidebar.slider("Fracción de Kelly (solo modo Kelly)", 0.10, 1.00, 0.25, 0.05)
st.sidebar.caption(
    f"1U = **{unidad_val:.2f}** | Tope ({max_stake_u:.1f}U) = **{max_stake_val:.2f}** ({max_stake_u * unidad_pct:.1f}% bankroll)"
)
usar_banda_optima = st.sidebar.checkbox(
    "🎯 Filtrar banda óptima (Prob Modelo 58%–72%)",
    value=True,
    help="Muestra el rango rentable validado (58%–72%) y oculta discrepancias extremas >72% (posible lesión/titularidad)."
)
prob_banda_min, prob_banda_max = st.sidebar.slider(
    "Banda Prob Modelo (%)",
    50, 95, (58, 72), 1,
    help="Configurable: desmarca el checkbox superior para ver todos los picks fuera de banda."
)

st.sidebar.markdown("---")
st.sidebar.subheader(f"📡 Control {proveedor_api}")
odds_games_parsed = []
active_cache_updated_at = None

if proveedor_api == "PropLine":
    cached_pl = load_disk_cache(CACHE_PROPLINE_EVENTS_FILE)
    if st.sidebar.button("🔄 Actualizar Cartelera + Props (PropLine)", width="stretch"):
        if not api_key:
            err_msg_pl = "API Key de PropLine vacía. Revisa PROPLINE_API_KEY en .env o pégala arriba."
            st.session_state["last_api_error"] = err_msg_pl
            st.sidebar.error(err_msg_pl)
        else:
            raw_ev, rem_pl, err_pl, upd_at = fetch_propline_events(api_key, force_refresh=True)
            if err_pl:
                st.session_state["last_api_error"] = f"Error PropLine: {err_pl}"
                st.sidebar.error(f"Error PropLine: {err_pl}")
            else:
                st.session_state.pop("last_api_error", None)
                st.session_state.pop("tab3_trends_sig", None)
                st.sidebar.success(f"Actualizado ({upd_at}) | {len(raw_ev)} partidos con props | Restantes hoy: **{rem_pl}**")
                cached_pl = load_disk_cache(CACHE_PROPLINE_EVENTS_FILE)

    if cached_pl:
        odds_games_parsed = [parse_propline_game_odds(ev) for ev in cached_pl["data"]]
        active_cache_updated_at = cached_pl.get("updated_at")
        st.sidebar.caption(
            f"💾 Caché PropLine activo ({active_cache_updated_at}) | {len(odds_games_parsed)} partidos | Restantes hoy: **{cached_pl.get('remaining', 'N/A')}**"
        )
    else:
        st.sidebar.info("Pulsa 'Actualizar Cartelera + Props (PropLine)' (1 solo llamado de 1,000/día).")
elif proveedor_api == "SportsGameOdds":
    cached_sgo = load_disk_cache(CACHE_SGO_EVENTS_FILE)
    if st.sidebar.button("🔄 Actualizar Cartelera + Props (SGO)", width="stretch"):
        if not api_key:
            err_msg_sgo = "API Key de SportsGameOdds vacía. Revisa SGO_API_KEY en .env o pégala arriba."
            st.session_state["last_api_error"] = err_msg_sgo
            st.sidebar.error(err_msg_sgo)
        else:
            raw_ev, rem_sgo, err_sgo, upd_at = fetch_sgo_events(api_key, force_refresh=True)
            if err_sgo:
                st.session_state["last_api_error"] = f"Error SportsGameOdds: {err_sgo}"
                st.sidebar.error(f"Error SGO: {err_sgo}")
            else:
                st.session_state.pop("last_api_error", None)
                st.session_state.pop("tab3_trends_sig", None)
                st.sidebar.success(f"Actualizado ({upd_at}) | {len(raw_ev)} partidos con props")
                cached_sgo = load_disk_cache(CACHE_SGO_EVENTS_FILE)

    if cached_sgo:
        odds_games_parsed = [parse_sgo_game_odds(ev) for ev in cached_sgo["data"]]
        active_cache_updated_at = cached_sgo.get("updated_at")
        st.sidebar.caption(f"💾 Caché SGO activo ({active_cache_updated_at}) | {len(odds_games_parsed)} partidos")
    else:
        st.sidebar.info("Pulsa 'Actualizar Cartelera + Props (SGO)' una vez al día.")
else:
    cached_games = load_disk_cache(CACHE_ODDS_GAMES_FILE)
    if st.sidebar.button("🔄 Actualizar Cartelera (3 créditos)", width="stretch"):
        if not api_key:
            err_msg_odds = "API Key de The Odds API vacía. Revisa ODDS_API_KEY en .env o pégala arriba."
            st.session_state["last_api_error"] = err_msg_odds
            st.sidebar.error(err_msg_odds)
        else:
            raw_odds, rem_credits, err_msg, upd_at = fetch_odds_games(api_key, force_refresh=True)
            if err_msg:
                st.session_state["last_api_error"] = f"Error The Odds API: {err_msg}"
                st.sidebar.error(f"Error The Odds API: {err_msg}")
            else:
                st.session_state.pop("last_api_error", None)
                st.session_state.pop("tab3_trends_sig", None)
                st.sidebar.success(f"Actualizado ({upd_at}) | Restantes: **{rem_credits}**")
                cached_games = load_disk_cache(CACHE_ODDS_GAMES_FILE)

    if cached_games:
        odds_games_parsed = [parse_odds_game_odds(g) for g in cached_games["data"]]
        active_cache_updated_at = cached_games.get("updated_at")
        st.sidebar.caption(f"💾 Caché activo ({active_cache_updated_at}) | Créditos: **{cached_games['remaining']}**")
    else:
        st.sidebar.info("Pulsa 'Actualizar Cartelera' una vez al día.")

cache_age_hours = get_cache_age_hours(active_cache_updated_at)
if cache_age_hours is not None and cache_age_hours > 12.0:
    st.sidebar.warning(
        f"⚠️ Caché de cuotas antiguo ({cache_age_hours:.1f} h · {active_cache_updated_at}). "
        f"Actualiza antes de analizar la jornada."
    )

# ==========================================================
# CARGA BASE
# ==========================================================
st.title("🏀 NBA Quant Analyzer v3.3 Pro")
st.caption(f"Temporada {season_sel} | Motor: {motor_modelo} | Fuente: {proveedor_api} · Solo Líneas Reales · Top Picks · Monte Carlo")

if st.session_state.get("last_api_error"):
    st.error(f"🚨 **{st.session_state['last_api_error']}**")

if cache_age_hours is not None and cache_age_hours > 12.0:
    st.warning(
        f"⚠️ **ALERTA DE CACHÉ DESACTUALIZADO:** Las cuotas cargadas de **{proveedor_api}** tienen **{cache_age_hours:.1f} horas** "
        f"(última descarga: `{active_cache_updated_at}`). Presiona **🔄 Actualizar Cartelera** en la barra lateral para bajar las líneas de hoy; "
        f"los partidos que ya comenzaron o pasaron quedan bloqueados automáticamente para no contaminar `predicciones_reales`."
    )

df_teams = get_league_team_metrics(season_sel)
df_team_logs = get_team_gamelogs(season_sel)
team_l10_map = compute_team_l10_metrics(df_team_logs)
all_players, norm_players_map = get_all_players()
abbr_to_full, full_to_abbr = get_team_maps()
abbr_to_team_id, full_to_team_id = get_team_id_maps()
player_pos_map = get_player_positions(season_sel)
df_injuries, player_inj_map, team_inj_map = get_nba_injuries()

# Carga diferida (lazy): NO cargamos ni entrenamos Ridge+Platt antes de dibujar las pestañas.
# Cada pestaña de proyección invoca `get_ml_runtime(...)` únicamente cuando lo necesita.

tab_top, tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "🏆 Top Picks del Día",
    "📅 Cartelera",
    "🔍 Escáner por Partido",
    "🎯 Player Props Pro",
    "🛡️ Matchups & Equipos",
    "🏥 Lesiones NBA",
    "⚔️ Monte Carlo Pro",
    "🎟️ Parlays & Escalera",
    "📊 Bankroll & ROI"
])

# ==========================================================
# TAB 0: TOP 5 / TOP 10 MEJORES APUESTAS DE TODO EL DÍA
# ==========================================================
with tab_top:
    st.subheader("🏆 Top Mejores Apuestas del Día (Solo Líneas Reales)")
    st.caption("Escanea toda la jornada NBA, descarta líneas de un solo lado (hitos falsos) y prioriza líneas principales 2-Way como las de Stake.com.")

    if not odds_games_parsed:
        st.warning(f"Primero presiona **🔄 Actualizar Cartelera** ({proveedor_api}) en la barra lateral izquierda para bajar los partidos de hoy.")
    else:
        tc1, tc2, tc3, tc4 = st.columns([1, 1.5, 2, 1.3])
        top_n = tc1.selectbox("Mostrar Top", [5, 10, 15, 20], index=1)
        modo_picks = tc2.selectbox("Tipo de apuestas", ["Player Props + Partidos", "Solo Player Props", "Solo Partidos (Monte Carlo)"])
        top_markets = tc3.multiselect(
            "Mercados de Player Props",
            ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"],
            default=["PTS", "REB", "AST", "FG3M", "PRA"]
        )
        orden_por = tc4.selectbox("Ordenar por", ["Score Quant (Recomendado)", "Mayor EV %"])

        tf1, tf2, tf3, tf4, tf5 = st.columns([1, 1, 1, 1.3, 1.3])
        min_ev_top = tf1.number_input("EV Real (T4) mín (%)", value=0.0, step=0.5, key="top_min_ev")
        cuota_min_top = tf2.number_input("Cuota mín.", value=1.75, min_value=1.05, max_value=5.0, step=0.05, key="top_c_min")
        cuota_max_top = tf3.number_input("Cuota máx.", value=2.30, min_value=1.20, max_value=15.0, step=0.05, key="top_c_max")
        min_hit_top = tf4.slider("Hit Rate L10 mín (%)", 0, 90, 55, 5, key="top_min_hit")
        min_min_top = tf5.slider("Minutos L5 mín", 0, 35, 20, 2, key="top_min_min")

        ck1, ck2, ck3 = st.columns(3)
        solo_two_way = ck1.checkbox(
            "✅ Solo líneas principales 2-Way (Over y Under reales)",
            value=True,
            help="Elimina líneas de hitos (ej. 5+ asistencias sin Under) que no existen en Stake.com."
        )
        uno_por_entidad = ck2.checkbox("Máx. 1 pick por jugador/partido", value=True)
        min_casas = ck3.slider("Mínimo de casas ofreciendo la línea", 1, 5, 1)

        st.caption(f"📋 Partidos cargados hoy: **{len(odds_games_parsed)}** | Fuente: **{proveedor_api}**")

        if st.button(f"⚡ Buscar Top {top_n} Mejores Apuestas de Hoy", type="primary", width="stretch"):
            all_candidates = []
            juegos_con_props = 0
            juegos_sin_cache = 0

            with st.spinner("Cargando estadísticas de la NBA y motor calibrado (caché local)..."):
                df_all_logs = get_all_season_player_gamelogs(season_sel)
                ml_engine_top, hist_logs_top, usar_ml_top = get_ml_runtime(
                    season_sel, df_teams, usar_modelo_ml, need_hist=True
                )

            logs_by_pid = {}
            if not df_all_logs.empty and "PLAYER_ID" in df_all_logs.columns:
                logs_by_pid = {pid: grp.reset_index(drop=True) for pid, grp in df_all_logs.groupby("PLAYER_ID")}

            prog_top = st.progress(0, text="Analizando todos los partidos de la jornada...")
            total_games = len(odds_games_parsed)
            live_records_top = []
            blocked_past_top = 0

            for g_idx, g_obj in enumerate(odds_games_parsed):
                partido_short = f"{g_obj['away'].split()[-1]} @ {g_obj['home'].split()[-1]}"
                commence_utc = g_obj.get("commence_time") or g_obj.get("commence")
                game_date_et = utc_to_nba_date(commence_utc)
                game_started = is_game_already_started(commence_utc, game_date_et)
                prog_top.progress((g_idx + 1) / max(1, total_games), text=f"Evaluando {partido_short} ({g_idx+1}/{total_games})...")

                if modo_picks in ("Player Props + Partidos", "Solo Partidos (Monte Carlo)") and not df_teams.empty:
                    all_candidates.extend(
                        evaluar_partido_para_top(
                            g_obj, df_teams, bankroll, kelly_frac,
                            max_stake=max_stake_val, flat_unit=flat_unit_val,
                            team_l10_map=team_l10_map,
                            team_inj_map=team_inj_map,
                            df_player_logs=df_all_logs,
                            norm_players_map=norm_players_map,
                            all_players=all_players,
                        )
                    )

                if modo_picks in ("Player Props + Partidos", "Solo Player Props") and top_markets:
                    props_g = []
                    if g_obj.get("provider") == "SportsGameOdds":
                        props_g = parse_sgo_player_props(g_obj["_raw_sgo"])
                    elif g_obj.get("provider") == "PropLine":
                        props_g = parse_propline_player_props(g_obj["_raw_propline"])
                    else:
                        c_ev = load_disk_cache(f"cache_props_{g_obj['id']}.json")
                        if c_ev:
                            props_g = parse_odds_player_props(c_ev["data"])
                        else:
                            juegos_sin_cache += 1

                    if props_g:
                        juegos_con_props += 1

                    for prop in props_g:
                        if prop["stat"] not in top_markets:
                            continue
                        matched_name = match_nba_player(prop["player"], norm_players_map)
                        if not matched_name:
                            continue
                        pid = all_players[matched_name]
                        df_p = logs_by_pid.get(pid)
                        if df_p is None or len(df_p) < 4:
                            continue

                        salud_badge, _ = get_player_injury_badge(matched_name, player_inj_map)
                        if "Out" in salud_badge or "Doubtful" in salud_badge:
                            continue

                        res = evaluar_prop_pro(
                            df_p, prop["stat"], prop["line"], prop["over"], prop["under"],
                            bankroll, kelly_frac, df_teams, abbr_to_full,
                            home_team=g_obj["home"], away_team=g_obj["away"],
                            ml_engine=ml_engine_top, usar_modelo_ml=usar_ml_top,
                            hist_extra_df=hist_logs_top.get(int(pid)),
                            max_stake=max_stake_val, flat_unit=flat_unit_val,
                            novig_over=prop.get("novig_over"),
                        )
                        if res["lado"] == "NONE":
                            continue

                        best_book = prop["over_book"] if res["lado"] == "OVER" else prop["under_book"]
                        if best_book == "N/A" or res["cuota_pick"] <= 1.01:
                            continue

                        # Guardar SOLO partidos que aún no comenzaron y con datos recientes de temporada activa
                        # REGLA ESTRICTA: guardar prob_over / prob_under CRUDAS del modelo (sin T4)
                        has_fresh_hist = (
                            "GAME_DATE_DT" in df_p.columns
                            and pd.notna(df_p["GAME_DATE_DT"].max())
                            and (pd.Timestamp(datetime.now().date()) - pd.Timestamp(df_p["GAME_DATE_DT"].max())).days <= 45
                        )
                        if game_started:
                            blocked_past_top += 1
                        elif has_fresh_hist:
                            live_records_top.append({
                                "game_date": game_date_et,
                                "event_id": str(g_obj.get("id", "")),
                                "home_team": g_obj["home"],
                                "away_team": g_obj["away"],
                                "player_id": int(pid),
                                "player_name": matched_name,
                                "stat": prop["stat"],
                                "line": float(prop["line"]),
                                "over_odds": float(prop["over"]) if prop["over"] > 1.01 else None,
                                "under_odds": float(prop["under"]) if prop["under"] > 1.01 else None,
                                "best_book": best_book,
                                "is_two_way": bool(prop.get("is_two_way", False)),
                                "novig_over": prop.get("novig_over"),
                                "provider": g_obj.get("provider", proveedor_api),
                                "model_version": res["model_version"],
                                "projected": float(res["proj"]),
                                "prob_over": float(res["prob_over"]),
                                "prob_under": float(res["prob_under"]),
                                "recommended_side": res["lado"],
                                "ev_pct": float(res["ev_pick_raw"]),
                                "kelly_stake": float(res["stake_pick"]),
                            })

                        if res["ev_pick"] <= 0 and res["prob_model_pick"] < 0.58:
                            continue

                        prob_model_pct = res["prob_model_pick"] * 100.0
                        prob_t4_pct = res["prob_t4_pick"] * 100.0
                        hit_l10_pick = res["hit_l10_pick"] * 100.0
                        comp_out = get_teammates_out(res["player_team"], matched_name, team_inj_map)
                        grado = asignar_grado(res["ev_pick"], hit_l10_pick, res["std_min"], salud_badge)
                        score_q = calcular_score_quant(res["ev_pick"], hit_l10_pick, prob_t4_pct, res["std_min"], salud_badge)

                        all_candidates.append({
                            "Score": score_q,
                            "Grado": grado,
                            "Tipo": "Player Prop",
                            "Partido": partido_short,
                            "Entidad": matched_name,
                            "Pick": f"{res['lado']} {prop['line']} {prop['stat']}",
                            "Mercado": prop["stat"],
                            "Mejor Casa": best_book,
                            "Casas": prop.get("books_seen", 1),
                            "2-Way": prop.get("is_two_way", False),
                            "Cuota": round(res["cuota_pick"], 2),
                            "Proyección": f"{res['proj']:.1f}",
                            "Prob. %": round(prob_t4_pct, 1),
                            "Prob Modelo %": round(prob_model_pct, 1),
                            "Prob T4 %": round(prob_t4_pct, 1),
                            "Hit L10 %": round(hit_l10_pick, 0),
                            "Min L5": round(res["min_l5"], 1),
                            "Salud": salud_badge,
                            "Bajas Eq.": f"{len(comp_out)} Out" if comp_out else "0",
                            "Alerta": res["alerta_discrepancia"],
                            "EV %": round(res["ev_pick"], 2),
                            "Stake Kelly": round(res["stake_pick"], 2),
                            "Matchup": res["matchup_txt"],
                            "_game_date": game_date_et,
                            "_commence_time_utc": commence_utc,
                            "_player_id": int(pid),
                            "_player_name": matched_name,
                            "_team_home": g_obj["home"],
                            "_team_away": g_obj["away"],
                            "_market_type": "PROP",
                            "_stat": prop["stat"],
                            "_side": res["lado"],
                            "_line": float(prop["line"]),
                        })

            prog_top.empty()
            st.session_state["last_live_records_top"] = live_records_top
            saved_msg = ""
            if auto_guardar_preds and live_records_top:
                n_up = upsert_predictions(live_records_top, DB_PATH)
                saved_msg = f" | 📝 {n_up} predicciones guardadas en historial real."
            if blocked_past_top > 0:
                saved_msg += f" | 🛡️ {blocked_past_top} líneas omitidas al guardar (partido ya iniciado/pasado)."

            if not all_candidates:
                st.warning(f"No se encontraron picks positivos con cuotas reales. Verifica si las casas ya publicaron líneas para hoy.{saved_msg}")
            else:
                st.session_state["top_day_raw"] = pd.DataFrame(all_candidates)
                info_extra = f" | Props reales en {juegos_con_props}/{total_games} partidos."
                if juegos_sin_cache > 0:
                    info_extra += f" ({juegos_sin_cache} partidos sin caché de props en The Odds API)."
                st.success(f"Análisis global completado: **{len(all_candidates)}** líneas reales con EV+ evaluadas{info_extra}{saved_msg}")

        if st.session_state.get("last_live_records_top") and not auto_guardar_preds:
            if st.button("💾 Guardar predicciones del Top del Día en historial real (0 créditos)", key="btn_save_live_top"):
                n_up = upsert_predictions(st.session_state["last_live_records_top"], DB_PATH)
                st.success(f"Se guardaron/actualizaron {n_up} predicciones reales en `predicciones_reales`.")

        if "top_day_raw" in st.session_state and not st.session_state["top_day_raw"].empty:
            df_all_top = st.session_state["top_day_raw"].copy()

            df_filt = df_all_top[
                (df_all_top["EV %"] >= min_ev_top) &
                (df_all_top["Cuota"] >= cuota_min_top) &
                (df_all_top["Cuota"] <= cuota_max_top) &
                (df_all_top["Casas"] >= min_casas)
            ].copy()

            if solo_two_way:
                df_filt = df_filt[df_filt["2-Way"] == True]

            if modo_picks == "Solo Player Props":
                df_filt = df_filt[df_filt["Tipo"] == "Player Prop"]
            elif modo_picks == "Solo Partidos (Monte Carlo)":
                df_filt = df_filt[df_filt["Tipo"] == "Partido (MC)"]

            mask_ok = (df_filt["Tipo"] == "Partido (MC)") | (
                (df_filt["Hit L10 %"] >= min_hit_top) &
                (df_filt["Min L5"] >= min_min_top) &
                (df_filt["Mercado"].isin(top_markets))
            )
            df_filt = df_filt[mask_ok]

            if usar_banda_optima and "Prob Modelo %" in df_filt.columns:
                mask_banda = (
                    (df_filt["Prob Modelo %"] >= prob_banda_min) &
                    (df_filt["Prob Modelo %"] <= prob_banda_max)
                )
                df_filt = df_filt[mask_banda]

            sort_col = "Score" if "Score" in orden_por else "EV %"
            df_filt = df_filt.sort_values(by=[sort_col, "EV %"], ascending=False)

            if uno_por_entidad:
                df_filt = df_filt.drop_duplicates(subset=["Entidad"], keep="first")

            df_top_show = df_filt.head(top_n).reset_index(drop=True)

            if df_top_show.empty:
                st.info("Ningún pick real supera los filtros actuales. Prueba ajustar la banda de Prob Modelo en la barra lateral o bajar el EV Real (T4) mín.")
            else:
                st.markdown(f"### 🥇 Top {len(df_top_show)} Mejores Apuestas de Hoy")

                n_cards = min(5, len(df_top_show))
                for idx in range(n_cards):
                    r = df_top_show.iloc[idx]
                    with st.container(border=True):
                        c_card, c_btn = st.columns([5.8, 1.0])
                        c_card.markdown(render_top_pick_card_html(idx, r, full_to_team_id), unsafe_allow_html=True)
                        c_btn.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
                        if c_btn.button("➕ Guardar", key=f"save_top_card_{idx}", width="stretch"):
                            sel_txt = f"{r['Entidad']} - {r['Pick']} ({r['Mejor Casa']})" if r["Tipo"] == "Player Prop" else f"{r['Pick']} ({r['Mejor Casa']})"
                            if modo_stake == "Unidad Fija (1U)":
                                st_val = round(min(unidad_val, max_stake_val), 2)
                            else:
                                st_val = round(min(max_stake_val, max(unidad_val * 0.25, float(r["Stake Kelly"]))), 2)
                            guardar_apuesta(
                                f"Top del Día ({r['Tipo']})",
                                sel_txt,
                                float(r["Cuota"]),
                                st_val,
                                game_date=r.get("_game_date"),
                                commence_time_utc=r.get("_commence_time_utc"),
                                player_id=r.get("_player_id"),
                                player_name=r.get("_player_name"),
                                team_home=r.get("_team_home"),
                                team_away=r.get("_team_away"),
                                market_type=r.get("_market_type"),
                                stat=r.get("_stat"),
                                side=r.get("_side"),
                                line=r.get("_line"),
                            )
                            st.toast(f"Guardado en Bankroll ({st_val:.2f}): {sel_txt}")

                st.markdown(f"##### 📋 Tabla Completa del Top {len(df_top_show)}")
                cols_show = [
                    "Score", "Grado", "Partido", "Entidad", "Pick", "Mejor Casa", "Casas",
                    "Cuota", "Proyección", "Prob Modelo %", "Prob T4 %", "Hit L10 %", "Min L5",
                    "Bajas Eq.", "EV %", "Stake Kelly", "Alerta", "Matchup"
                ]
                cols_show = [c for c in cols_show if c in df_top_show.columns]
                st.dataframe(
                    df_top_show[cols_show].style.map(color_ev_cell, subset=["EV %"]),
                    width="stretch",
                    hide_index=True
                )

                resumen_lines = [f"🏀 TOP {len(df_top_show)} PICKS NBA ({datetime.now().strftime('%d/%m/%Y')}):"]
                for i, r in df_top_show.iterrows():
                    nom = f"{r['Entidad']} — {r['Pick']}" if r["Tipo"] == "Player Prop" else f"{r['Partido']}: {r['Pick']}"
                    resumen_lines.append(
                        f"{i+1}. {r['Grado']} {nom} @ {r['Cuota']} ({r['Mejor Casa']}) | Proy: {r['Proyección']} | EV: {r['EV %']:+.1f}% | L10: {int(r['Hit L10 %'])}%"
                    )
                with st.expander("📋 Copiar resumen de los mejores picks del día"):
                    st.code("\n".join(resumen_lines), language=None)

# ==========================================================
# TAB 1: CARTELERA Y MEJORES CUOTAS (LINE SHOPPING)
# ==========================================================
with tab1:
    st.subheader("Cartelera NBA y Mejores Cuotas (Line Shopping)")
    if odds_games_parsed:
        rows_odds = []
        for g in odds_games_parsed:
            ml_vis_txt = f"{g['ml_away']:.2f} ({g['ml_away_book']})" if g["ml_away"] > 1.01 else "N/A"
            ml_loc_txt = f"{g['ml_home']:.2f} ({g['ml_home_book']})" if g["ml_home"] > 1.01 else "N/A"
            tot_txt = f"{g['total_line']:.1f}" if g["total_line"] > 100 else "N/A"
            rows_odds.append({
                "Visitante": g["away"],
                "Mejor ML Vis": ml_vis_txt,
                "Local": g["home"],
                "Mejor ML Loc": ml_loc_txt,
                "Spread Loc": f"{g['spread_home']:+.1f}" if g["spread_home"] != 0 else "N/A",
                "Total O/U": tot_txt,
                "Casas": g["books_count"]
            })
        st.dataframe(pd.DataFrame(rows_odds), width="stretch", hide_index=True)
    else:
        games = get_today_games()
        if not games:
            st.info("No hay partidos en vivo o programados en este momento en NBA.com.")
        else:
            rows = []
            for g in games:
                away, home = g["awayTeam"], g["homeTeam"]
                rows.append({
                    "Visitante": f"{away['teamCity']} {away['teamName']} ({away['wins']}-{away['losses']})",
                    "Pts Vis": away["score"],
                    "Local": f"{home['teamCity']} {home['teamName']} ({home['wins']}-{home['losses']})",
                    "Pts Loc": home["score"],
                    "Estado / Hora": g["gameStatusText"]
                })
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

# ==========================================================
# TAB 2: ESCÁNER AUTOMÁTICO +EV POR PARTIDO
# ==========================================================
with tab2:
    st.subheader("🔍 Escáner Automático +EV por Partido (Solo Líneas Reales)")
    st.caption("Analiza las líneas de un partido específico descartando cuotas falsas o mercados incompletos.")

    if not odds_games_parsed:
        st.warning(f"Presiona **🔄 Actualizar Cartelera** ({proveedor_api}) en la barra lateral para cargar los partidos de hoy.")
    else:
        s1, s2, s3 = st.columns([2, 1, 2])
        g_labels_scan = {f"{g['away']} @ {g['home']}": g for g in odds_games_parsed}
        sel_scan_lbl = s1.selectbox("Partido a escanear", list(g_labels_scan.keys()), key="scan_game_sel")
        min_ev_filter = s2.number_input("EV mínimo (%)", value=0.0, step=1.0)
        stat_filter = s3.multiselect(
            "Mercados a evaluar",
            ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"],
            default=["PTS", "REB", "AST", "PRA"]
        )

        game_obj = g_labels_scan[sel_scan_lbl]
        is_sgo = (game_obj.get("provider") == "SportsGameOdds")
        is_propline = (game_obj.get("provider") == "PropLine")
        is_bulk = is_sgo or is_propline

        f1, f2, f3, f4, f5, f6 = st.columns([1.2, 1.3, 1.1, 1.1, 0.9, 0.9])
        forzar_api = False if is_bulk else f1.checkbox("Forzar descarga nueva", value=False)
        if is_propline:
            f1.caption("⚡ PropLine: caché local (0 llamadas extra).")
        elif is_sgo:
            f1.caption("⚡ SGO: caché local (0 créditos extra).")
        solo_2w_scan = f2.checkbox("Solo líneas 2-Way (O/U reales)", value=True, key="scan_2w")
        ocultar_out = f3.checkbox("Ocultar Out / Doubtful", value=True)
        solo_positivos = f4.checkbox("Solo grados A+, A y B", value=False)
        cuota_min_scan = f5.number_input("Cuota mín.", value=1.75, min_value=1.05, max_value=5.0, step=0.05, key="scan_c_min")
        cuota_max_scan = f6.number_input("Cuota máx.", value=2.30, min_value=1.20, max_value=15.0, step=0.05, key="scan_c_max")

        if is_bulk:
            btn_label = "🚀 Escanear Props del Partido (0 créditos extra)"
        else:
            cache_file = f"cache_props_{game_obj['id']}.json"
            cached_ev = load_disk_cache(cache_file)
            req_api_markets = [REVERSE_MARKET_MAP[m] for m in stat_filter]
            cache_covers_all = bool(cached_ev and set(req_api_markets).issubset(set(cached_ev.get("markets", []))))
            btn_label = (
                "🚀 Escanear desde Caché Local (0 créditos)"
                if (cache_covers_all and not forzar_api)
                else f"🚀 Descargar y Escanear ({len(req_api_markets)} créditos aprox.)"
            )

        if st.button(btn_label, type="primary"):
            if not stat_filter:
                st.error("Selecciona al menos un mercado.")
            else:
                props_raw = []
                origen = ""
                err_s = None

                if is_propline:
                    props_raw = parse_propline_player_props(game_obj["_raw_propline"])
                    origen = "⚡ PropLine (Caché local - 0 llamadas extra)"
                elif is_sgo:
                    props_raw = parse_sgo_player_props(game_obj["_raw_sgo"])
                    origen = "⚡ SportsGameOdds (Caché local - 0 créditos extra)"
                else:
                    req_api_markets = [REVERSE_MARKET_MAP[m] for m in stat_filter]
                    cache_file = f"cache_props_{game_obj['id']}.json"
                    cached_ev = load_disk_cache(cache_file)
                    cache_covers_all = bool(cached_ev and set(req_api_markets).issubset(set(cached_ev.get("markets", []))))
                    if (not cache_covers_all or forzar_api) and not api_key:
                        err_s = "Pega tu API Key en la barra lateral para descargar estos mercados."
                    else:
                        with st.spinner("Cargando líneas de todas las casas..."):
                            ev_data, rem_s, err_s, from_cache = fetch_event_player_props(
                                api_key, game_obj["id"], req_api_markets, force_refresh=forzar_api
                            )
                        if not err_s:
                            props_raw = parse_odds_player_props(ev_data)
                            origen = "💾 Caché Local (0 créditos)" if from_cache else f"📡 The Odds API (Restantes: {rem_s})"

                if err_s:
                    st.error(f"Error al obtener props: {err_s}")
                else:
                    st.session_state["loaded_props"] = props_raw
                    st.session_state["loaded_game"] = game_obj

                    props_filtrados = [p for p in props_raw if p["stat"] in stat_filter]
                    if not props_filtrados:
                        st.warning("Aún no hay Player Props publicados para los mercados seleccionados en este partido.")
                    else:
                        with st.spinner("Evaluando jugadores con estadísticas de NBA.com y motor calibrado..."):
                            ml_engine_scan, hist_logs_scan, usar_ml_scan = get_ml_runtime(
                                season_sel, df_teams, usar_modelo_ml, need_hist=True
                            )
                            unique_players = sorted(list({p["player"] for p in props_filtrados}))
                            gamelog_cache = {}
                            for p_name in unique_players:
                                matched = match_nba_player(p_name, norm_players_map)
                                if matched:
                                    df_g = get_player_gamelog(all_players[matched], season_sel)
                                    if not df_g.empty and len(df_g) >= 3:
                                        gamelog_cache[p_name] = (matched, df_g)

                        resultados = []
                        live_records_scan = []
                        scan_commence_utc = game_obj.get("commence_time") or game_obj.get("commence")
                        scan_game_date_et = utc_to_nba_date(scan_commence_utc)
                        scan_game_started = is_game_already_started(scan_commence_utc, scan_game_date_et)
                        blocked_past_scan = 0
                        for prop in props_filtrados:
                            if prop["player"] not in gamelog_cache:
                                continue
                            matched_name, df_p = gamelog_cache[prop["player"]]
                            pid_scan = int(all_players[matched_name])
                            res = evaluar_prop_pro(
                                df_p, prop["stat"], prop["line"], prop["over"], prop["under"],
                                bankroll, kelly_frac, df_teams, abbr_to_full,
                                home_team=game_obj["home"], away_team=game_obj["away"],
                                ml_engine=ml_engine_scan, usar_modelo_ml=usar_ml_scan,
                                hist_extra_df=hist_logs_scan.get(pid_scan),
                                max_stake=max_stake_val, flat_unit=flat_unit_val,
                                novig_over=prop.get("novig_over"),
                            )
                            if res["lado"] == "NONE":
                                continue
                            best_book = prop["over_book"] if res["lado"] == "OVER" else prop["under_book"]
                            if best_book == "N/A" or res["cuota_pick"] <= 1.01:
                                continue

                            # REGLA ESTRICTA: guardar prob_over / prob_under CRUDAS del modelo (sin T4)
                            has_fresh_scan = (
                                "GAME_DATE_DT" in df_p.columns
                                and pd.notna(df_p["GAME_DATE_DT"].max())
                                and (pd.Timestamp(datetime.now().date()) - pd.Timestamp(df_p["GAME_DATE_DT"].max())).days <= 45
                            )
                            if scan_game_started:
                                blocked_past_scan += 1
                            elif has_fresh_scan:
                                live_records_scan.append({
                                    "game_date": scan_game_date_et,
                                    "event_id": str(game_obj.get("id", "")),
                                    "home_team": game_obj["home"],
                                    "away_team": game_obj["away"],
                                    "player_id": pid_scan,
                                    "player_name": matched_name,
                                    "stat": prop["stat"],
                                    "line": float(prop["line"]),
                                    "over_odds": float(prop["over"]) if prop["over"] > 1.01 else None,
                                    "under_odds": float(prop["under"]) if prop["under"] > 1.01 else None,
                                    "best_book": best_book,
                                    "is_two_way": bool(prop.get("is_two_way", False)),
                                    "novig_over": prop.get("novig_over"),
                                    "provider": game_obj.get("provider", proveedor_api),
                                    "model_version": res["model_version"],
                                    "projected": float(res["proj"]),
                                    "prob_over": float(res["prob_over"]),
                                    "prob_under": float(res["prob_under"]),
                                    "recommended_side": res["lado"],
                                    "ev_pct": float(res["ev_pick_raw"]),
                                    "kelly_stake": float(res["stake_pick"]),
                                })

                            salud_badge, _ = get_player_injury_badge(matched_name, player_inj_map)
                            comp_out = get_teammates_out(res["player_team"], matched_name, team_inj_map)
                            novig_p = prop["novig_over"] if res["lado"] == "OVER" else prop["novig_under"]
                            prob_model_pick = res["prob_model_pick"]
                            prob_t4_pick = res["prob_t4_pick"]
                            grado = asignar_grado(res["ev_pick"], res["hit_l10_pick"] * 100, res["std_min"], salud_badge)

                            resultados.append({
                                "Grado": grado,
                                "Jugador": matched_name,
                                "Salud": salud_badge,
                                "Bajas Eq.": f"{len(comp_out)} Out" if comp_out else "0",
                                "Pick": f"{res['lado']} {prop['line']} {prop['stat']}",
                                "2-Way": prop.get("is_two_way", False),
                                "Mejor Casa": best_book,
                                "Casas": prop.get("books_seen", 1),
                                "Cuota": round(res["cuota_pick"], 2),
                                "Proy.": round(res["proj"], 1),
                                "Prob Modelo %": round(prob_model_pick * 100, 1),
                                "Prob T4 %": round(prob_t4_pick * 100, 1),
                                "NoVig Mkt %": round(novig_p * 100, 1),
                                "Hit L10 %": round(res["hit_l10_pick"] * 100, 0),
                                "Min L5": round(res["min_l5"], 1),
                                "B2B": "⚠️ Sí" if res["es_b2b"] else "No",
                                "Matchup": res["matchup_txt"],
                                "Mercado": prop["stat"],
                                "Dist.": res["dist_name"],
                                "EV %": round(res["ev_pick"], 2),
                                "Stake Kelly": round(res["stake_pick"], 2),
                                "Alerta": res["alerta_discrepancia"],
                                "_game_date": scan_game_date_et,
                                "_commence_time_utc": scan_commence_utc,
                                "_player_id": pid_scan,
                                "_player_name": matched_name,
                                "_team_home": game_obj["home"],
                                "_team_away": game_obj["away"],
                                "_market_type": "PROP",
                                "_stat": prop["stat"],
                                "_side": res["lado"],
                                "_line": float(prop["line"]),
                            })

                        df_scan = pd.DataFrame(resultados).sort_values(by="EV %", ascending=False).reset_index(drop=True) if resultados else pd.DataFrame()
                        st.session_state["scan_results"] = df_scan
                        st.session_state["last_live_records_scan"] = live_records_scan
                        scan_saved_msg = ""
                        if auto_guardar_preds and live_records_scan:
                            n_up_scan = upsert_predictions(live_records_scan, DB_PATH)
                            scan_saved_msg = f" | 📝 {n_up_scan} guardadas en historial real"
                        if blocked_past_scan > 0:
                            scan_saved_msg += f" | 🛡️ {blocked_past_scan} omitidas al guardar (partido ya iniciado/pasado)"
                        st.session_state["last_scan_msg"] = f"Escaneo completo: {len(df_scan)} líneas reales | Origen: **{origen}**{scan_saved_msg}"
                        st.rerun()

        if st.session_state.get("last_scan_msg"):
            st.success(st.session_state["last_scan_msg"])

        if st.session_state.get("last_live_records_scan") and not auto_guardar_preds:
            if st.button("💾 Guardar predicciones de este partido en historial real (0 créditos)", key="btn_save_live_scan"):
                n_up_scan = upsert_predictions(st.session_state["last_live_records_scan"], DB_PATH)
                st.success(f"Se guardaron/actualizaron {n_up_scan} predicciones reales en `predicciones_reales`.")

        if "scan_results" in st.session_state and not st.session_state["scan_results"].empty:
            df_res = st.session_state["scan_results"]
            df_view = df_res[
                (df_res["EV %"] >= min_ev_filter)
                & (df_res["Mercado"].isin(stat_filter))
                & (df_res["Cuota"] >= cuota_min_scan)
                & (df_res["Cuota"] <= cuota_max_scan)
            ].copy()
            if solo_2w_scan:
                df_view = df_view[df_view["2-Way"] == True]
            if ocultar_out:
                df_view = df_view[~df_view["Salud"].str.contains("Out|Doubtful", case=False, na=False)]
            if solo_positivos:
                df_view = df_view[df_view["Grado"].str.contains("A\\+|✅ A|🟡 B", regex=True)]
            if usar_banda_optima and "Prob Modelo %" in df_view.columns:
                df_view = df_view[
                    (df_view["Prob Modelo %"] >= prob_banda_min)
                    & (df_view["Prob Modelo %"] <= prob_banda_max)
                ]

            if df_view.empty:
                st.info("Ninguna línea cumple con los filtros actuales.")
            else:
                top3 = df_view.head(3)
                render_scanner_top3_cards(top3)

                priority_scan_cols = [
                    "Jugador", "Pick", "Cuota", "Proy.", "Prob Modelo %", "Prob T4 %",
                    "EV %", "Mejor Casa", "Grado", "NoVig Mkt %", "Hit L10 %",
                    "Min L5", "Salud", "Bajas Eq.", "B2B", "Matchup", "Stake Kelly", "Alerta",
                ]
                scan_display_cols = [c for c in priority_scan_cols if c in df_view.columns]
                st.dataframe(
                    df_view[scan_display_cols].style.map(color_ev_cell, subset=["EV %"]),
                    width="stretch",
                    hide_index=True,
                    key="scan_df_table",
                    column_config={
                        "Jugador": st.column_config.TextColumn("Jugador", width="medium"),
                        "Pick": st.column_config.TextColumn("Pick", width="medium"),
                        "Cuota": st.column_config.NumberColumn("Cuota", format="%.2f", width="small"),
                        "Proy.": st.column_config.NumberColumn("Proy.", format="%.1f", width="small"),
                        "Prob Modelo %": st.column_config.NumberColumn("Prob Modelo %", format="%.1f%%", width="small"),
                        "Prob T4 %": st.column_config.NumberColumn("Prob T4 %", format="%.1f%%", width="small"),
                        "EV %": st.column_config.NumberColumn("EV %", format="%+.1f%%", width="small"),
                        "Mejor Casa": st.column_config.TextColumn("Mejor Casa", width="small"),
                        "NoVig Mkt %": st.column_config.NumberColumn("NoVig %", format="%.1f%%", width="small"),
                        "Hit L10 %": st.column_config.NumberColumn("Hit L10 %", format="%.0f%%", width="small"),
                        "Min L5": st.column_config.NumberColumn("Min L5", format="%.1f", width="small"),
                        "Stake Kelly": st.column_config.NumberColumn("Stake", format="%.2f", width="small"),
                    },
                )

                # Un único formulario limpio con claves estables (evita duplicados visuales al re-ejecutar)
                with st.expander("➕ Enviar pick del Escáner a Mi Bankroll", expanded=False):
                    pick_opts = [
                        f"#{idx_p+1} {r['Grado']} {r['Jugador']} - {r['Pick']} @ {r['Cuota']:.2f} ({r['Mejor Casa']} | EV {r['EV %']:+.1f}%)"
                        for idx_p, (_, r) in enumerate(df_view.iterrows())
                    ]
                    g1, g2, g3, g4 = st.columns([2.8, 1, 0.8, 1])
                    idx_save = g1.selectbox(
                        "Elige el pick (preseleccionado #1 mejor EV)",
                        range(len(pick_opts)),
                        index=0,
                        format_func=lambda i: pick_opts[i],
                        key="scan_pick_select",
                    )
                    row_save = df_view.iloc[idx_save]
                    default_scan_stake = (
                        round(min(unidad_val, max_stake_val), 2)
                        if modo_stake == "Unidad Fija (1U)"
                        else round(min(max_stake_val, max(1.0, float(row_save["Stake Kelly"]))), 2)
                    )
                    stake_save = g2.number_input(
                        "Stake",
                        min_value=0.5,
                        max_value=float(max(max_stake_val, unidad_val)),
                        value=float(default_scan_stake),
                        step=0.5,
                        key=f"scan_stake_{idx_save}",
                    )
                    es_test_scan = g3.checkbox(
                        "Test",
                        value=False,
                        key="scan_is_test",
                        help="Marca como apuesta de prueba (se podrá borrar en Modo Auditoría).",
                    )
                    if g4.button("Guardar Pick", width="stretch", key="btn_scan_save_pick"):
                        guardar_apuesta(
                            "Escáner +EV",
                            f"{row_save['Jugador']} - {row_save['Pick']} ({row_save['Mejor Casa']})",
                            float(row_save["Cuota"]),
                            stake_save,
                            game_date=row_save.get("_game_date"),
                            commence_time_utc=row_save.get("_commence_time_utc"),
                            player_id=row_save.get("_player_id"),
                            player_name=row_save.get("_player_name"),
                            team_home=row_save.get("_team_home"),
                            team_away=row_save.get("_team_away"),
                            market_type=row_save.get("_market_type", "PROP"),
                            stat=row_save.get("_stat", row_save["Mercado"]),
                            side=row_save.get("_side"),
                            line=row_save.get("_line"),
                            is_test=int(es_test_scan),
                        )
                        st.success(f"Guardado en Mi Bankroll: {row_save['Jugador']} - {row_save['Pick']} @ {float(row_save['Cuota']):.2f}")

# ==========================================================
# TAB 3: PLAYER PROPS PRO (TENDENCIAS + TARJETA PRO + L15)
# ==========================================================
with tab3:
    t3_hdr_l, t3_hdr_r = st.columns([3.4, 1.1])
    t3_hdr_l.subheader("🎯 Player Props Pro — Tendencias del Día y Tarjeta Visual")
    force_rebuild_t3 = t3_hdr_r.button("🔄 Recalcular lista", width="stretch", key="btn_rebuild_tab3_trends")

    team_list = sorted(df_teams["TEAM_NAME"].tolist()) if not df_teams.empty else []
    player_keys = sorted(all_players.keys())
    stat_options = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]

    # 1. Resolver fuente de props para Tab 3 (con fallback inteligente automático a SportsGameOdds)
    odds_props_mtimes = ()
    missing_odds_games = []
    tab3_games_source = odds_games_parsed
    tab3_source_label = proveedor_api
    tab3_sgo_fallback_updated = None

    if proveedor_api == "The Odds API":
        mt_list = []
        for g_ev in odds_games_parsed:
            cf_path = Path(f"cache_props_{g_ev['id']}.json")
            if cf_path.exists():
                mt_list.append((g_ev["id"], int(cf_path.stat().st_mtime)))
            else:
                missing_odds_games.append(g_ev)
        odds_props_mtimes = tuple(mt_list)

        # Fallback automático: si no hay cache_props_*.json locales para hoy en The Odds API, usar SGO automáticamente
        if not odds_props_mtimes:
            cached_sgo_fb = load_disk_cache(CACHE_SGO_EVENTS_FILE)
            if cached_sgo_fb and cached_sgo_fb.get("data"):
                tab3_games_source = [parse_sgo_game_odds(ev) for ev in cached_sgo_fb["data"]]
                tab3_source_label = "SportsGameOdds (fallback)"
                tab3_sgo_fallback_updated = cached_sgo_fb.get("updated_at")
                st.markdown(
                    f'<div class="quant-badge-sgo">⚡ Props cargados automáticamente desde SportsGameOdds'
                    f' <span style="opacity:0.75;font-weight:500;">({html_escape(str(tab3_sgo_fallback_updated or "caché local"))})</span></div>',
                    unsafe_allow_html=True,
                )

        # Expander secundario opcional para descargar props de The Odds API y comparar cuotas (0 descargas automáticas)
        if missing_odds_games:
            n_miss = len(missing_odds_games)
            n_tot_g = len(odds_games_parsed)
            with st.expander(
                f"📡 Comparar con The Odds API — Descargar Player Props faltantes ({n_miss}/{n_tot_g} partidos)",
                expanded=(tab3_sgo_fallback_updated is None),
            ):
                st.caption(
                    "Opcional: descarga los Player Props directamente de The Odds API para comparar cuotas (se guardan en disco)."
                )
                dl_c1, dl_c2 = st.columns([2.4, 1.4])
                dl_markets_t3 = dl_c1.multiselect(
                    "Mercados a descargar",
                    stat_options,
                    default=["PTS", "REB", "AST", "FG3M", "PRA"],
                    key="tab3_odds_dl_markets",
                )
                est_credits_t3 = n_miss * len(dl_markets_t3)
                btn_dl_label = f"🔄 Descargar Player Props ({est_credits_t3} créditos)"
                if dl_c2.button(
                    btn_dl_label,
                    width="stretch",
                    disabled=(not dl_markets_t3),
                    key="btn_tab3_dl_odds_props",
                ):
                    if not api_key:
                        st.error("API Key de The Odds API vacía. Revisa ODDS_API_KEY en .env o pégala en la barra lateral.")
                    else:
                        req_api_mkts = [REVERSE_MARKET_MAP[m] for m in dl_markets_t3]
                        prog_dl = st.progress(0, text="Descargando Player Props desde The Odds API...")
                        dl_errors = []
                        last_rem = "N/A"
                        for idx_m, g_ev in enumerate(missing_odds_games):
                            lbl_ev = f"{g_ev['away'].split()[-1]} @ {g_ev['home'].split()[-1]}"
                            prog_dl.progress((idx_m + 1) / max(1, n_miss), text=f"Descargando {lbl_ev} ({idx_m+1}/{n_miss})...")
                            _, rem_m, err_m, _ = fetch_event_player_props(
                                api_key, g_ev["id"], req_api_mkts, force_refresh=False
                            )
                            last_rem = rem_m
                            if err_m:
                                dl_errors.append(f"{lbl_ev}: {err_m}")
                        prog_dl.empty()
                        st.session_state.pop("tab3_trends_sig", None)
                        if dl_errors:
                            st.error("Errores al descargar Player Props:\n- " + "\n- ".join(dl_errors))
                        else:
                            st.success(f"Player Props cacheados para {n_miss} partidos | Créditos restantes: **{last_rem}**")
                            st.rerun()

    # 2. Construir / reutilizar tabla de Tendencias del Día (0 créditos API extra, con caché en disco)
    _, _, _eng_mtime_t3 = get_saved_engine_disk_status(season_sel)
    _gl_fp_t3 = compute_gamelogs_fingerprint(Path("data/cache/nba"))
    trends_sig = (
        season_sel,
        tab3_source_label,
        tab3_sgo_fallback_updated or active_cache_updated_at,
        odds_props_mtimes,
        motor_modelo,
        round(float(_eng_mtime_t3), 1),
        _gl_fp_t3,
        round(float(bankroll), 2),
        modo_stake,
        round(float(max_stake_u), 2),
        round(float(kelly_frac), 2),
    )
    if (
        force_rebuild_t3
        or st.session_state.get("tab3_trends_sig") != trends_sig
        or "tab3_trends_df" not in st.session_state
    ):
        df_trends_disk = None if force_rebuild_t3 else _load_tab3_trends_disk_cache(trends_sig)
        if df_trends_disk is not None:
            df_trends_raw = df_trends_disk
        elif tab3_games_source:
            with st.spinner("Calculando tendencias L15 de todos los props 2-Way de hoy (0 créditos)..."):
                df_all_logs_t3 = get_all_season_player_gamelogs(season_sel)
                ml_engine_t3, hist_logs_t3, usar_ml_t3 = get_ml_runtime(
                    season_sel, df_teams, usar_modelo_ml, need_hist=True
                )
                df_trends_raw = build_props_trends_df(
                    odds_games_parsed=tab3_games_source,
                    df_all_logs=df_all_logs_t3,
                    all_players=all_players,
                    norm_players_map=norm_players_map,
                    df_teams=df_teams,
                    abbr_to_full=abbr_to_full,
                    full_to_abbr=full_to_abbr,
                    player_inj_map=player_inj_map,
                    bankroll=bankroll,
                    kelly_frac=kelly_frac,
                    max_stake_val=max_stake_val,
                    flat_unit_val=flat_unit_val,
                    ml_engine=ml_engine_t3,
                    usar_modelo_ml=usar_ml_t3,
                    hist_logs_by_pid=hist_logs_t3,
                )
                if not df_trends_raw.empty:
                    _save_tab3_trends_disk_cache(trends_sig, df_trends_raw)
        else:
            df_trends_raw = pd.DataFrame()
        st.session_state["tab3_trends_df"] = df_trends_raw
        st.session_state["tab3_trends_sig"] = trends_sig

    df_trends_raw = st.session_state.get("tab3_trends_df", pd.DataFrame())
    selected_row = None

    if not df_trends_raw.empty:
        # Barra superior de filtros Pro (explorador completo desacoplado de la banda de barra lateral)
        with st.container(border=True):
            f1, f2, f3, f4 = st.columns([2.2, 1.4, 1.4, 0.9])
            t3_markets = f1.multiselect(
                "Mercado",
                stat_options,
                default=["PTS", "REB", "AST", "FG3M", "PRA"],
                key="tab3_mkt_filter",
            )
            t3_search = f2.text_input("Buscar jugador", placeholder="Ej: Tatum, Jokic...", key="tab3_search")
            t3_sort = f3.selectbox(
                "Ordenar por",
                ["% Acierto L15", "Score / EV T4"],
                index=0,
                key="tab3_sort_mode",
            )
            t3_side_filt = f4.selectbox("Lado", ["Todos", "OVER", "UNDER"], index=0, key="tab3_side_filter")

            c_f1, c_f2, c_f3, c_f4, c_f5 = st.columns([1.25, 1.25, 1.1, 1.2, 1.3])
            t3_only_today = c_f1.checkbox("Solo partidos de hoy", value=True, key="tab3_only_today")
            t3_one_per_player = c_f2.checkbox("1 pick por jugador", value=True, key="tab3_one_per_player")
            t3_hide_out = c_f3.checkbox("Sin lesionados", value=True, key="tab3_hide_out")
            t3_main_odds = c_f4.checkbox("Cuotas 1.75–2.30", value=False, key="tab3_main_odds_v2")
            t3_only_band = c_f5.checkbox("Solo Banda 58%–72%", value=False, key="tab3_only_band")

        df_t_view = df_trends_raw.copy()

        # Filtro de jornada actual en hora Bolivia (UTC-4, con corte de madrugada 03:00 BO para partidos West Coast)
        if t3_only_today and "_game_date" in df_t_view.columns:
            now_bo = datetime.now(timezone.utc) - timedelta(hours=4)
            today_slate_bo = (now_bo - timedelta(hours=3)).strftime("%Y-%m-%d")
            df_today_sub = df_t_view[df_t_view["_game_date"] == today_slate_bo]
            if not df_today_sub.empty:
                df_t_view = df_today_sub.copy()
            else:
                # Si el caché solo tiene fechas futuras/anteriores, mostrar el día más próximo disponible
                avail_dates = sorted([d for d in df_t_view["_game_date"].dropna().unique().tolist() if d])
                if avail_dates:
                    df_t_view = df_t_view[df_t_view["_game_date"] == avail_dates[0]].copy()

        if t3_markets:
            df_t_view = df_t_view[df_t_view["Prop"].isin(t3_markets)]

        # Cuando el usuario elige OVER o UNDER explícito, evaluar TODOS los jugadores disponibles en ese lado
        if t3_side_filt == "OVER" and "_hit_l15_over" in df_t_view.columns:
            df_t_view["Lado"] = "OVER"
            df_t_view["Pick"] = df_t_view.apply(lambda r: f"▲ OVER {float(r['Línea']):.1f} {r['Prop']}", axis=1)
            df_t_view["Cuota"] = df_t_view["_over_odds"].round(2)
            df_t_view["% Acierto L15"] = df_t_view["_hit_l15_over"]
            df_t_view["EV Real (T4)"] = df_t_view["_ev_over_t4"]
            df_t_view["Prob Modelo %"] = df_t_view["_prob_over_pct"]
            df_t_view["Score"] = df_t_view["_score_over"]
            df_t_view["Casa"] = df_t_view["_over_book"]
            df_t_view["Banda"] = df_t_view.apply(
                lambda r: "🎯" if (58.0 <= float(r["Prob Modelo %"]) <= 72.0 and float(r["EV Real (T4)"]) > 0.0) else "",
                axis=1,
            )
        elif t3_side_filt == "UNDER" and "_hit_l15_under" in df_t_view.columns:
            df_t_view["Lado"] = "UNDER"
            df_t_view["Pick"] = df_t_view.apply(lambda r: f"▼ UNDER {float(r['Línea']):.1f} {r['Prop']}", axis=1)
            df_t_view["Cuota"] = df_t_view["_under_odds"].round(2)
            df_t_view["% Acierto L15"] = df_t_view["_hit_l15_under"]
            df_t_view["EV Real (T4)"] = df_t_view["_ev_under_t4"]
            df_t_view["Prob Modelo %"] = df_t_view["_prob_under_pct"]
            df_t_view["Score"] = df_t_view["_score_under"]
            df_t_view["Casa"] = df_t_view["_under_book"]
            df_t_view["Banda"] = df_t_view.apply(
                lambda r: "🎯" if (58.0 <= float(r["Prob Modelo %"]) <= 72.0 and float(r["EV Real (T4)"]) > 0.0) else "",
                axis=1,
            )

        if t3_main_odds:
            df_t_view = df_t_view[(df_t_view["Cuota"] >= 1.75) & (df_t_view["Cuota"] <= 2.30)]
        if t3_hide_out:
            df_t_view = df_t_view[~df_t_view["Salud"].str.contains("Out|Doubtful", case=False, na=False)]
        if t3_only_band:
            df_t_view = df_t_view[
                (df_t_view["Prob Modelo %"] >= 58.0)
                & (df_t_view["Prob Modelo %"] <= 72.0)
            ]
        if t3_search.strip():
            q_norm = normalize_name(t3_search)
            df_t_view = df_t_view[df_t_view["Jugador"].apply(lambda x: q_norm in normalize_name(x))]

        if t3_sort == "% Acierto L15":
            df_t_view = df_t_view.sort_values(
                by=["% Acierto L15", "EV Real (T4)", "Score"],
                ascending=[False, False, False],
            )
        else:
            df_t_view = df_t_view.sort_values(
                by=["Score", "EV Real (T4)", "% Acierto L15"],
                ascending=[False, False, False],
            )

        if t3_one_per_player:
            df_t_view = df_t_view.drop_duplicates(subset=["Jugador"], keep="first")

        df_t_view = df_t_view.reset_index(drop=True)

        n_jug_hoy = int(df_t_view["Jugador"].nunique()) if not df_t_view.empty else 0
        n_opt_band = int((df_t_view["Banda"] == "🎯").sum()) if ("Banda" in df_t_view.columns and not df_t_view.empty) else 0
        scope_txt = "hoy" if t3_only_today else "en cartelera"
        st.caption(
            f"📊 **{n_jug_hoy} jugadores {scope_txt}** ({len(df_t_view)} props) · Ordenados por **{t3_sort}** · "
            f"🎯 **{n_opt_band}** en banda óptima 58%–72% (+EV) · Clic en una fila para ver tarjeta."
        )

        if df_t_view.empty:
            st.info("Ningún jugador cumple los filtros actuales. Prueba desmarcar alguno de los filtros de arriba.")
        else:
            # Asegurar columnas visuales si el caché en sesión es anterior
            if "Foto" not in df_t_view.columns and "_pid" in df_t_view.columns:
                df_t_view["Foto"] = df_t_view["_pid"].apply(
                    lambda pid_v: f"https://cdn.nba.com/headshots/nba/latest/260x190/{int(pid_v)}.png"
                )
            if "Pick" not in df_t_view.columns:
                df_t_view["Pick"] = df_t_view.apply(
                    lambda r: f"{'▲' if r['Lado']=='OVER' else '▼'} {r['Lado']} {float(r['Línea']):.1f} {r['Prop']}",
                    axis=1,
                )
            if "Banda" not in df_t_view.columns:
                df_t_view["Banda"] = df_t_view.apply(
                    lambda r: "🎯" if (58.0 <= float(r["Prob Modelo %"]) <= 72.0 and float(r["EV Real (T4)"]) > 0.0) else "",
                    axis=1,
                )

            trend_display_cols = [
                "Foto", "Jugador", "Partido", "Pick", "Banda", "Cuota",
                "Media L15", "Proy Ridge", "EV Real (T4)", "% Acierto L15",
            ]
            event_sel = st.dataframe(
                df_t_view[trend_display_cols],
                on_select="rerun",
                selection_mode="single-row",
                width="stretch",
                hide_index=True,
                height=360,
                row_height=42,
                key="tab3_trends_table",
                column_config={
                    "Foto": st.column_config.ImageColumn("", width="small"),
                    "Jugador": st.column_config.TextColumn("Jugador", width="medium"),
                    "Partido": st.column_config.TextColumn("Partido", width="small"),
                    "Pick": st.column_config.TextColumn("Pick", width="medium"),
                    "Banda": st.column_config.TextColumn("🎯", width="small", help="En banda óptima 58%–72% con +EV T4"),
                    "Cuota": st.column_config.NumberColumn("Cuota", format="%.2f", width="small"),
                    "Media L15": st.column_config.NumberColumn("Media L15", format="%.1f", width="small"),
                    "Proy Ridge": st.column_config.NumberColumn("Proy", format="%.1f", width="small"),
                    "EV Real (T4)": st.column_config.NumberColumn("EV T4", format="%+.1f%%", width="small"),
                    "% Acierto L15": st.column_config.ProgressColumn(
                        "% L15", min_value=0, max_value=100, format="%.0f%%", width="small"
                    ),
                },
            )
            sel_rows = event_sel.selection.rows if event_sel and hasattr(event_sel, "selection") else []
            sel_idx = sel_rows[0] if sel_rows and sel_rows[0] < len(df_t_view) else 0
            selected_row = df_t_view.iloc[sel_idx]
    else:
        st.info(
            f"No hay props 2-Way en caché para **{proveedor_api}** todavía. "
            "Actualiza la cartelera en la barra lateral o utiliza el **Modo Manual** abajo."
        )

    # 2. Modo Manual opcional en expander (siempre disponible para jugadores fuera de cuotas)
    usar_modo_manual = (selected_row is None)
    with st.expander("🛠️ Modo Manual (simular un jugador o línea que no esté en cuotas)", expanded=(selected_row is None)):
        if selected_row is not None:
            usar_modo_manual = st.checkbox(
                "Activar Modo Manual (reemplaza la selección de la tabla de arriba)",
                value=False,
                key="tab3_manual_toggle_live",
            )
        else:
            st.caption("Modo Manual activo automáticamente mientras no haya props en caché para el proveedor seleccionado.")
        mc1, mc2, mc3, mc4 = st.columns([2, 1, 1, 1])
        man_player = mc1.selectbox("Jugador", player_keys, index=0, key="tab3_man_player")
        man_stat = mc2.selectbox("Mercado", stat_options, index=0, key="tab3_man_stat")
        man_line = mc3.number_input("Línea", min_value=0.5, value=20.5, step=0.5, key="tab3_man_line")
        man_cond = mc4.selectbox("Condición", ["Local", "Visitante"], key="tab3_man_cond")

        mc5, mc6, mc7, mc8 = st.columns([2, 1, 1, 1])
        man_rival = mc5.selectbox("Rival de Hoy", ["Sin ajuste"] + team_list, index=0, key="tab3_man_rival")
        man_over = mc6.number_input("Cuota OVER (tu casa)", min_value=1.05, value=1.85, step=0.05, key="tab3_man_over")
        man_under = mc7.number_input("Cuota UNDER (tu casa)", min_value=1.05, value=1.85, step=0.05, key="tab3_man_under")
        man_usage = mc8.slider("Ajuste Usage %", -15, 20, 0, 1, key="tab3_man_usage", help="Sube si falta una estrella del mismo equipo.")

    # 3. Resolver contexto del jugador activo (desde fila clicada o Modo Manual)
    if usar_modo_manual or selected_row is None:
        player_name = man_player
        stat_col = man_stat
        linea = float(man_line)
        condicion = man_cond
        rival = man_rival
        cuota_over = float(man_over)
        cuota_under = float(man_under)
        usage_slider = int(man_usage)
        novig_over_sel = None
        over_book_sel = "Manual"
        under_book_sel = "Manual"
        sel_home_team = None
        sel_away_team = None
        sel_commence_utc = None
        sel_game_date = (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
    else:
        player_name = str(selected_row["Jugador"])
        stat_col = str(selected_row["Prop"])
        linea = float(selected_row["Línea"])
        condicion = str(selected_row["_condicion"])
        rival = str(selected_row["_opp_full"]) if selected_row["_opp_full"] in team_list else "Sin ajuste"
        cuota_over = float(selected_row["_over_odds"])
        cuota_under = float(selected_row["_under_odds"])
        novig_over_sel = selected_row.get("_novig_over")
        over_book_sel = str(selected_row.get("_over_book", "Mercado"))
        under_book_sel = str(selected_row.get("_under_book", "Mercado"))
        sel_home_team = selected_row.get("_home_team")
        sel_away_team = selected_row.get("_away_team")
        sel_commence_utc = selected_row.get("_commence_time_utc")
        sel_game_date = selected_row.get("_game_date")
        usage_slider = 0

    # 4. Tarjeta visual Pro + Gráfico L15 + Acciones
    if player_name and player_name in all_players:
        pid_sel = int(all_players[player_name])
        salud_p, info_p = get_player_injury_badge(player_name, player_inj_map)
        if info_p:
            if "out" in info_p["Estado"].lower():
                st.error(f"🚨 **ALERTA DE LESIÓN:** {player_name} figura como **{info_p['Estado']}** ({info_p['Detalle']}).")
            else:
                st.warning(f"⚠️ **REPORTE DE LESIÓN:** {player_name} figura como **{info_p['Estado']}** ({info_p['Detalle']}).")

        df_p = get_player_gamelog(pid_sel, season_sel)
        if df_p.empty or len(df_p) < 3:
            st.warning("No hay suficientes partidos registrados esta temporada para este jugador.")
        else:
            p_abbr = str(df_p.iloc[0]["MATCHUP"]).split()[0]
            p_team_full = abbr_to_full.get(p_abbr, "")
            comp_out = get_teammates_out(p_team_full, player_name, team_inj_map)
            if comp_out:
                nombres_out = ", ".join([f"{x['Jugador']} ({x['Estado']})" for x in comp_out])
                st.info(f"🩺 **Bajas reportadas en {p_team_full}:** {nombres_out}")

            # Controles rápidos de ajuste (B2B informativo si es Ridge + Usage %)
            dias_desc, auto_b2b = detectar_descanso(df_p)
            adj_c1, adj_c2 = st.columns([2.6, 1.4])
            if usar_modelo_ml:
                adj_c1.checkbox(
                    f"ℹ️ Fatiga Back-to-Back (informativo): {'Sí (0 días descanso)' if auto_b2b else f'No ({dias_desc} días descanso)'} — Ridge + Platt ya incluye descanso.",
                    value=auto_b2b,
                    disabled=True,
                    key=f"tab3_b2b_info_{pid_sel}",
                )
                es_b2b_manual = auto_b2b
            else:
                es_b2b_manual = adj_c1.checkbox(
                    f"Aplicar fatiga Back-to-Back (-4%) — Detectado: {'Sí (0 días descanso)' if auto_b2b else f'No ({dias_desc} días descanso)'}",
                    value=auto_b2b,
                    key=f"tab3_b2b_heur_{pid_sel}",
                )

            if not usar_modo_manual and selected_row is not None:
                usage_slider = adj_c2.slider(
                    "Ajuste Usage % (lesión compañero)",
                    -15, 20, 0, 1,
                    key=f"tab3_live_usage_{pid_sel}_{stat_col}",
                )

            ml_engine_p, hist_logs_p, usar_ml_p = get_ml_runtime(
                season_sel, df_teams, usar_modelo_ml, need_hist=True
            )
            res = evaluar_prop_pro(
                df_p, stat_col, linea, cuota_over, cuota_under, bankroll, kelly_frac,
                df_teams, abbr_to_full,
                home_team=sel_home_team,
                away_team=sel_away_team,
                condicion_manual=condicion if not sel_home_team else None,
                rival_manual=rival if not sel_home_team else None,
                b2b_override=es_b2b_manual,
                usage_boost=1.0 + (usage_slider / 100.0),
                ml_engine=ml_engine_p,
                usar_modelo_ml=usar_ml_p,
                hist_extra_df=hist_logs_p.get(pid_sel),
                max_stake=max_stake_val,
                flat_unit=flat_unit_val,
                novig_over=novig_over_sel,
            )
            forced_side_t3 = (
                str(selected_row["Lado"])
                if (not usar_modo_manual and selected_row is not None and str(selected_row.get("Lado", "")) in ("OVER", "UNDER"))
                else None
            )
            lado_rec = forced_side_t3 or (res["lado"] if res["lado"] in ("OVER", "UNDER") else "OVER")
            cuota_rec = cuota_over if lado_rec == "OVER" else cuota_under
            book_rec = over_book_sel if lado_rec == "OVER" else under_book_sel
            ev_rec_side = res["ev_over"] if lado_rec == "OVER" else res["ev_under"]
            hit_l10_rec_side = (res["hit_l10_over"] if lado_rec == "OVER" else (1.0 - res["hit_l10_over"])) * 100.0
            prob_mod_rec_side = res["prob_over"] if lado_rec == "OVER" else res["prob_under"]
            prob_t4_rec_side = res["prob_over_t4"] if lado_rec == "OVER" else res["prob_under_t4"]
            res_card_view = dict(res)
            res_card_view["ev_pick"] = ev_rec_side
            res_card_view["prob_model_pick"] = prob_mod_rec_side
            res_card_view["prob_t4_pick"] = prob_t4_rec_side
            grado = asignar_grado(ev_rec_side, hit_l10_rec_side, res["std_min"], salud_p)

            # Warning amarillo explícito cuando Prob Modelo > 72%
            if prob_mod_rec_side > 0.72:
                st.warning(
                    f"⚠️ **Discrepancia extrema (>72%):** Prob Modelo = **{prob_mod_rec_side*100:.1f}%** "
                    f"(fuera de banda óptima 58%–72%). Revisar lesiones/titulares antes de apostar."
                )

            # Banner de señal (corregido: sin '✅ A SEÑAL' pegado)
            if ev_rec_side >= 1.5:
                ev_show = ev_rec_side
                st_show = res["stake_over"] if lado_rec == "OVER" else res["stake_under"]
                msg_sig = (
                    f"Grado {grado} · **SEÑAL {lado_rec} {linea:.1f} {stat_col}** | "
                    f"Proy: **{res['proj']:.1f}** ({res['dist_name']}) | "
                    f"EV Real (T4): **{ev_show:+.1f}%** | Stake: **{st_show:.2f}** ({st_show/unidad_val:.2f}U)"
                )
                if lado_rec == "OVER":
                    st.success(msg_sig)
                else:
                    st.info(msg_sig)
            else:
                st.warning(
                    f"Grado {grado} · **SIN VALOR CLARO (T4)** | Proy: **{res['proj']:.1f}** | "
                    f"EV T4 Over: {res['ev_over']:+.1f}% | EV T4 Under: {res['ev_under']:+.1f}%"
                )

            # Métricas L15 para la Tarjeta Visual Pro
            df_l15 = df_p.head(15)
            n_l15 = len(df_l15)
            media_l15 = float(df_l15[stat_col].mean()) if n_l15 > 0 else 0.0
            hits_l15 = int((df_l15[stat_col] > linea).sum()) if lado_rec == "OVER" else int((df_l15[stat_col] < linea).sum())

            opp_full_card = rival if rival != "Sin ajuste" else (
                sel_away_team if (sel_home_team and p_team_full == sel_home_team) else (sel_home_team or "")
            )
            opp_abbr_card = full_to_abbr.get(opp_full_card, opp_full_card.split()[-1][:3].upper() if opp_full_card else "NBA")
            team_id_self = abbr_to_team_id.get(p_abbr) or full_to_team_id.get(p_team_full)
            team_id_opp = abbr_to_team_id.get(opp_abbr_card) or full_to_team_id.get(opp_full_card)
            pos_str = player_pos_map.get(pid_sel, "")

            render_prop_dark_card(
                player_name=player_name,
                player_id=pid_sel,
                team_full=p_team_full,
                team_abbr=p_abbr,
                team_id=team_id_self,
                opp_full=opp_full_card,
                opp_abbr=opp_abbr_card,
                opp_id=team_id_opp,
                condicion=condicion,
                position=pos_str,
                stat_col=stat_col,
                lado=lado_rec,
                linea=linea,
                cuota_pick=cuota_rec,
                book_name=book_rec,
                media_l15=media_l15,
                hits_l15=hits_l15,
                n_l15=n_l15,
                res=res_card_view,
                usar_modelo_ml=usar_modelo_ml,
                df_p=df_p,
                game_date_str=sel_game_date,
            )

            # Selector compacto de ventana + Gráfico de barras L15 (estilo PropAnalytix/Outlier)
            ch_top_l, ch_top_r = st.columns([3.0, 1.2])
            ch_top_l.markdown(f"##### 📊 Rendimiento Reciente — {player_name} ({lado_rec} {linea:.1f} {stat_col})")
            win_opts = [w for w in [5, 10, 15, 20] if w <= max(5, len(df_p))] or [len(df_p)]
            def_win_idx = win_opts.index(15) if 15 in win_opts else len(win_opts) - 1
            n_games_chart = ch_top_r.radio(
                "Ventana",
                win_opts,
                index=def_win_idx,
                format_func=lambda w: f"L{w}",
                horizontal=True,
                label_visibility="collapsed",
                key=f"tab3_win_{pid_sel}_{stat_col}",
            )
            fig_l15 = build_l15_prop_chart(df_p, stat_col, linea, lado_rec, res["proj"], n_games=min(n_games_chart, len(df_p)))
            st.plotly_chart(fig_l15, width="stretch")

            fac = res["factors"]
            if res.get("model_version") == ML_MODEL_VERSION:
                st.caption(
                    f"**Matchup:** {res['matchup_txt']} | **Modelo:** {res['dist_name']} (`{res['model_version']}`) | "
                    f"**Base Ridge:** {res['base_proj']:.2f} · **Ajuste Rival:** {res.get('opp_adj', 0.0):+.2f} · **Usage:** x{fac['Usage']:.2f}"
                )
            else:
                st.caption(
                    f"**Matchup:** {res['matchup_txt']} | **Modelo:** {res['dist_name']} | "
                    f"**Factores:** Loc x{fac['Localía']:.2f} · Rival x{fac['Rival']:.2f} · Pace x{fac['Pace']:.2f} · B2B x{fac['B2B']:.2f} · Usage x{fac['Usage']:.2f}"
                )

            # Registrar apuesta (preselecciona automáticamente OVER o UNDER según la señal)
            with st.expander("➕ Registrar esta apuesta en Mi Bankroll", expanded=False):
                b1, b2, b3, b4 = st.columns([2, 1, 0.8, 1])
                side_opts = [f"OVER {linea:.1f} {stat_col}", f"UNDER {linea:.1f} {stat_col}"]
                default_side_idx = 0 if lado_rec == "OVER" else 1
                side_pick = b1.selectbox(
                    "Lado elegido (preseleccionado por señal)",
                    side_opts,
                    index=default_side_idx,
                    key=f"tab3_reg_side_{pid_sel}_{stat_col}_{linea}_{lado_rec}",
                )
                is_over_pick = side_pick.startswith("OVER")
                cuota_pick_reg = cuota_over if is_over_pick else cuota_under
                book_pick_reg = over_book_sel if is_over_pick else under_book_sel
                stake_default = (
                    round(min(unidad_val, max_stake_val), 2)
                    if modo_stake == "Unidad Fija (1U)"
                    else round(min(max_stake_val, max(unidad_val * 0.25, float(res["stake_over"] if is_over_pick else res["stake_under"]))), 2)
                )
                stake_reg = b2.number_input(
                    "Stake a apostar",
                    min_value=0.5,
                    value=max(0.5, float(stake_default)),
                    step=0.5,
                    key=f"tab3_reg_stake_{pid_sel}_{stat_col}_{linea}_{lado_rec}",
                )
                es_test_prop = b3.checkbox(
                    "Test",
                    value=False,
                    key="prop_is_test",
                    help="Marca como apuesta de prueba (se podrá borrar en Modo Auditoría).",
                )
                if b4.button("Guardar Apuesta", width="stretch", key="btn_tab3_save_prop"):
                    t_home_p = sel_home_team or (p_team_full if condicion == "Local" else (rival if rival != "Sin ajuste" else None))
                    t_away_p = sel_away_team or ((rival if rival != "Sin ajuste" else None) if condicion == "Local" else p_team_full)
                    sel_label_save = f"{player_name} - {side_pick} ({book_pick_reg})" if book_pick_reg != "Manual" else f"{player_name} - {side_pick}"
                    guardar_apuesta(
                        "Player Prop",
                        sel_label_save,
                        cuota_pick_reg,
                        stake_reg,
                        game_date=sel_game_date,
                        commence_time_utc=sel_commence_utc,
                        player_id=pid_sel,
                        player_name=player_name,
                        team_home=t_home_p,
                        team_away=t_away_p,
                        market_type="PROP",
                        stat=stat_col,
                        side="OVER" if is_over_pick else "UNDER",
                        line=float(linea),
                        is_test=int(es_test_prop),
                    )
                    st.success(f"Apuesta guardada en tu historial: {sel_label_save} @ {cuota_pick_reg:.2f}")

            # Expanders limpios debajo del gráfico: Splits, Alt-Lines y Compañero Ausente
            with st.expander("📊 Splits de Temporada, Local/Visitante y H2H", expanded=False):
                splits_rows = [
                    ("Últimos 5", df_p.head(5)),
                    ("Últimos 10", df_p.head(10)),
                    ("Últimos 15", df_p.head(15)),
                    ("Temporada Completa", df_p),
                    ("Local", df_p[df_p["LOC"] == "Local"]),
                    ("Visitante", df_p[df_p["LOC"] == "Visitante"]),
                    ("En Victorias (W)", df_p[df_p["WL"] == "W"]),
                    ("En Derrotas (L)", df_p[df_p["WL"] == "L"]),
                ]
                if opp_full_card and opp_full_card in full_to_abbr:
                    r_abbr = full_to_abbr[opp_full_card]
                    splits_rows.append((f"H2H vs {r_abbr}", df_p[df_p["OPP_ABBR"] == r_abbr]))

                sp_data = []
                for lbl, sub in splits_rows:
                    if len(sub) > 0:
                        hit_cond = (sub[stat_col] > linea) if lado_rec == "OVER" else (sub[stat_col] < linea)
                        sp_data.append({
                            "Split": lbl,
                            "PJ": len(sub),
                            f"Prom {stat_col}": round(sub[stat_col].mean(), 1),
                            "Prom MIN": round(sub["MIN_NUM"].mean(), 1),
                            f"Acierto {lado_rec} {linea:.1f}": f"{hit_cond.mean()*100:.0f}%",
                        })
                st.dataframe(pd.DataFrame(sp_data), width="stretch", hide_index=True)

            with st.expander("🪜 Líneas Alternativas (Alt-Lines / Parlays)", expanded=False):
                alt_lines = sorted(list(set([max(0.5, linea + d) for d in [-2.0, -1.0, 0.0, 1.0, 2.0]])))
                alt_rows = []
                for al in alt_lines:
                    p_ov_m, _ = calcular_prob_over_modelo(al, res["proj"], res["std_dev"], stat_col)
                    h10_al = float((df_p.head(10)[stat_col] > al).mean())
                    p_ov = 0.75 * p_ov_m + 0.25 * h10_al
                    p_un = 1.0 - p_ov
                    alt_rows.append({
                        "Línea Alt": f"{al:.1f}" + (" ⭐" if al == linea else ""),
                        "Prob Over": f"{p_ov*100:.1f}%",
                        "Cuota Justa O": round(1.0 / p_ov, 2) if p_ov > 0.01 else 99.0,
                        "Prob Under": f"{p_un*100:.1f}%",
                        "Cuota Justa U": round(1.0 / p_un, 2) if p_un > 0.01 else 99.0,
                        "Hit L10 O": f"{h10_al*100:.0f}%",
                    })
                st.dataframe(pd.DataFrame(alt_rows), width="stretch", hide_index=True)

            with st.expander("🩺 Analizar Impacto de Compañero Ausente (Rendimiento CON vs. SIN)", expanded=False):
                st.caption(f"Cruza los partidos de esta temporada donde el compañero de **{p_team_full or p_abbr}** NO jugó.")
                sugeridos = [match_nba_player(x["Jugador"], norm_players_map) for x in comp_out]
                sugeridos = [x for x in sugeridos if x and x != player_name]

                # Obtener compañeros reales del equipo actual (p_abbr) ordenados por minutos promedio
                teammates_team = []
                df_season_roster = get_all_season_player_gamelogs(season_sel)
                if not df_season_roster.empty and {"PLAYER_NAME", "TEAM_ABBREVIATION", "MIN_NUM"}.issubset(df_season_roster.columns):
                    latest_team_per_player = df_season_roster.drop_duplicates(subset=["PLAYER_ID"], keep="first")
                    same_team_pids = set(
                        latest_team_per_player[latest_team_per_player["TEAM_ABBREVIATION"] == p_abbr]["PLAYER_ID"].tolist()
                    )
                    sub_tm = df_season_roster[df_season_roster["PLAYER_ID"].isin(same_team_pids)]
                    if not sub_tm.empty:
                        tm_ranked = (
                            sub_tm.groupby("PLAYER_NAME", as_index=False)["MIN_NUM"]
                            .mean()
                            .sort_values("MIN_NUM", ascending=False)["PLAYER_NAME"]
                            .tolist()
                        )
                        for raw_tm in tm_ranked:
                            m_tm = raw_tm if raw_tm in all_players else match_nba_player(raw_tm, norm_players_map)
                            if m_tm and m_tm != player_name and m_tm not in teammates_team:
                                teammates_team.append(m_tm)

                opciones_comp = sugeridos + [p for p in teammates_team if p not in sugeridos]
                if not opciones_comp:
                    opciones_comp = [p for p in player_keys if p != player_name]

                ic1, ic2 = st.columns([3, 1])
                comp_sel = ic1.selectbox(
                    f"Compañero de {p_abbr} a evaluar (bajas de hoy primero)",
                    opciones_comp,
                    key=f"comp_onoff_{pid_sel}_{p_abbr}",
                )
                if ic2.button("Calcular Split", width="stretch", key=f"btn_tab3_onoff_{pid_sel}_{p_abbr}"):
                    with st.spinner(f"Cruzando partidos con {comp_sel}..."):
                        df_comp = get_player_gamelog(all_players[comp_sel], season_sel)
                    gid_p = "GAME_ID" if "GAME_ID" in df_p.columns else ("Game_ID" if "Game_ID" in df_p.columns else None)
                    gid_c = "GAME_ID" if "GAME_ID" in df_comp.columns else ("Game_ID" if "Game_ID" in df_comp.columns else None)
                    if df_comp.empty or not gid_p or not gid_c:
                        st.warning(f"No hay partidos cruzables para {comp_sel} esta temporada.")
                    else:
                        comp_games = set(df_comp[gid_c].tolist())
                        con_comp = df_p[df_p[gid_p].isin(comp_games)]
                        sin_comp = df_p[~df_p[gid_p].isin(comp_games)]

                        o1, o2, o3 = st.columns(3)
                        avg_con = con_comp[stat_col].mean() if len(con_comp) > 0 else 0.0
                        avg_sin = sin_comp[stat_col].mean() if len(sin_comp) > 0 else 0.0
                        diff_onoff = avg_sin - avg_con

                        o1.metric(f"CON {comp_sel}", f"{avg_con:.1f} {stat_col}", f"{len(con_comp)} partidos")
                        o2.metric(f"SIN {comp_sel}", f"{avg_sin:.1f} {stat_col}", f"{len(sin_comp)} partidos")
                        o3.metric("Impacto (SIN - CON)", f"{diff_onoff:+.1f} {stat_col}", f"Hit SIN: {(sin_comp[stat_col]>linea).mean()*100:.0f}%" if len(sin_comp) > 0 else "N/A")

# ==========================================================
# TAB 4: MATCHUPS & DEFENSA DE EQUIPOS
# ==========================================================
with tab4:
    st.subheader("🛡️ Ranking Defensivo y Ritmo de Equipos (Detector de Spots)")
    st.caption("Identifica los equipos más rápidos (Pace alto) y las defensas más permisivas por estadística antes de buscar props.")
    if df_teams.empty:
        st.warning("No se pudieron cargar las métricas de equipos.")
    else:
        m_sort = st.selectbox(
            "Ordenar por (mayor = defensa más permisiva / ritmo más rápido):",
            ["OPP_PTS", "OPP_PRA", "OPP_REB", "OPP_AST", "OPP_FG3M", "PACE", "NET_RATING", "DEF_RATING"]
        )
        asc = True if m_sort == "DEF_RATING" else False
        df_t_view = df_teams[[
            "TEAM_NAME", "W", "L", "PACE", "OFF_RATING", "DEF_RATING", "NET_RATING",
            "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M", "OPP_PRA"
        ]].sort_values(by=m_sort, ascending=asc).reset_index(drop=True)
        df_t_view.index = df_t_view.index + 1

        c_top, c_bot = st.columns(2)
        with c_top:
            st.markdown(f"**🎯 Top 5 mejores rivales para buscar OVER en `{m_sort}`:**")
            st.dataframe(df_t_view.head(5)[["TEAM_NAME", m_sort, "PACE", "DEF_RATING"]], width="stretch")
        with c_bot:
            st.markdown(f"**🧱 Top 5 rivales más duros (ideales para UNDER) en `{m_sort}`:**")
            st.dataframe(df_t_view.tail(5)[["TEAM_NAME", m_sort, "PACE", "DEF_RATING"]], width="stretch")

        st.markdown("##### Tabla Completa de los 30 Equipos")
        st.dataframe(df_t_view, width="stretch")

# ==========================================================
# TAB 5: REPORTE DE LESIONES NBA
# ==========================================================
with tab5:
    h_inj1, h_inj2 = st.columns([4, 1])
    h_inj1.subheader("🏥 Reporte Oficial de Lesiones NBA (En Vivo - ESPN)")
    if h_inj2.button("🔄 Refrescar ESPN", width="stretch", key="btn_refresh_espn_inj"):
        df_injuries, player_inj_map, team_inj_map = get_nba_injuries(force_refresh=True)
        st.rerun()

    cached_inj_meta = load_disk_cache(CACHE_INJURIES_FILE)
    if cached_inj_meta and cached_inj_meta.get("updated_at"):
        st.caption(f"Última actualización ESPN: **{cached_inj_meta['updated_at']}** (caché automático 10 min)")

    if df_injuries.empty:
        st.warning("No se pudo conectar con el reporte de lesiones de ESPN en este momento. Pulsa **🔄 Refrescar ESPN** arriba para reintentar.")
    else:
        n_out = int(df_injuries["Estado"].str.contains("out", case=False, na=False).sum())
        n_dtd = int(df_injuries["Estado"].str.contains("day-to-day|questionable|doubtful", case=False, na=False).sum())
        st.caption(f"Total jugadores en reporte: **{len(df_injuries)}** | 🔴 Out: **{n_out}** | 🟡 Day-To-Day / Questionable: **{n_dtd}**")

        i1, i2, i3 = st.columns([2, 2, 2])
        eq_filtro = i1.multiselect("Equipo", sorted(df_injuries["Equipo"].unique().tolist()))
        est_filtro = i2.multiselect("Estado", sorted(df_injuries["Estado"].unique().tolist()))
        busq_jug = i3.text_input("Buscar jugador", placeholder="Ej: LeBron, Jokic...")

        df_inj_view = df_injuries.copy()
        if eq_filtro:
            df_inj_view = df_inj_view[df_inj_view["Equipo"].isin(eq_filtro)]
        if est_filtro:
            df_inj_view = df_inj_view[df_inj_view["Estado"].isin(est_filtro)]
        if busq_jug:
            q = normalize_name(busq_jug)
            df_inj_view = df_inj_view[df_inj_view["Jugador"].apply(lambda x: q in normalize_name(x))]

        st.dataframe(df_inj_view, width="stretch", hide_index=True)

# ==========================================================
# TAB 6: SIMULADOR MONTE CARLO PRO (CORRELACIONADO + SPREAD)
# ==========================================================
with tab6:
    st.subheader("⚔️ Simulador Monte Carlo Pro (10,000 simulaciones bivariadas)")
    if df_teams.empty:
        st.warning("No se pudieron cargar las estadísticas avanzadas de los equipos.")
    else:
        t_names = sorted(df_teams["TEAM_NAME"].tolist())
        idx_h, idx_a, def_ou, def_ml_h, def_sp = 0, 1, 226.5, 1.85, -3.5
        selected_g_mc = None

        if odds_games_parsed:
            mc_labels = ["Selección manual"] + [
                f"{g['away']} @ {g['home']} (Spread {g['spread_home']:+.1f} | O/U {g['total_line']} | ML Loc {g['ml_home']})"
                for g in odds_games_parsed
            ]
            mc_pick = st.selectbox("⚡ Cargar partido y cuotas reales de hoy:", mc_labels)
            if mc_pick != "Selección manual":
                g_mc = odds_games_parsed[mc_labels.index(mc_pick) - 1]
                selected_g_mc = g_mc
                hm = match_team_in_df(g_mc["home"], df_teams)
                am = match_team_in_df(g_mc["away"], df_teams)
                if hm in t_names: idx_h = t_names.index(hm)
                if am in t_names: idx_a = t_names.index(am)
                def_ou = g_mc["total_line"] if g_mc["total_line"] >= 180 else 225.5
                def_ml_h = g_mc["ml_home"] if g_mc["ml_home"] >= 1.05 else 1.85
                def_sp = g_mc["spread_home"]

        c1, c2, c3, c4, c5 = st.columns([2, 2, 1, 1, 1])
        home_t = c1.selectbox("Equipo Local", t_names, index=idx_h)
        away_t = c2.selectbox("Equipo Visitante", t_names, index=idx_a)
        spread_home = c3.number_input("Spread Local", min_value=-25.5, max_value=25.5, value=float(def_sp), step=0.5)
        linea_ou = c4.number_input("Línea Total O/U", min_value=180.0, value=float(def_ou), step=0.5)
        cuota_ml_home = c5.number_input("Cuota ML Loc", min_value=1.05, value=float(def_ml_h), step=0.05)

        if home_t == away_t:
            st.warning("Selecciona dos equipos distintos.")
        else:
            mc_opt1, mc_opt2 = st.columns([2.2, 2.2])
            aplicar_bajas_mc = mc_opt1.checkbox(
                "🩺 Aplicar ajuste automático por bajas ESPN y fatiga B2B",
                value=True,
                key="mc_apply_inj_b2b",
                help="Desmarca para comparar la simulación base (60% Temp + 40% L10) sin ajustes de lesiones ni descanso.",
            )
            usar_hibrido_l10 = mc_opt2.checkbox(
                "📈 Usar Ratings Híbridos (60% Temporada + 40% L10)",
                value=True,
                key="mc_use_hybrid_l10",
                help="Desmarca para comparar contra ratings fijos 100% de temporada.",
            )

            h_raw = df_teams[df_teams["TEAM_NAME"] == home_t].iloc[0]
            a_raw = df_teams[df_teams["TEAM_NAME"] == away_t].iloc[0]
            h_hyb = build_hybrid_team_metrics(
                h_raw, team_l10_map,
                w_season=0.60 if usar_hibrido_l10 else 1.0,
                w_l10=0.40 if usar_hibrido_l10 else 0.0,
            )
            a_hyb = build_hybrid_team_metrics(
                a_raw, team_l10_map,
                w_season=0.60 if usar_hibrido_l10 else 1.0,
                w_l10=0.40 if usar_hibrido_l10 else 0.0,
            )

            mc_comm_sel = (selected_g_mc.get("commence_time") or selected_g_mc.get("commence")) if selected_g_mc else None
            mc_gd_sel = utc_to_nba_date(mc_comm_sel) if mc_comm_sel else (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")

            df_p_logs_mc = get_all_season_player_gamelogs(season_sel)
            inj_h_val, det_inj_h = calcular_ajuste_lesiones_equipo(home_t, team_inj_map, df_p_logs_mc, norm_players_map, all_players)
            inj_a_val, det_inj_a = calcular_ajuste_lesiones_equipo(away_t, team_inj_map, df_p_logs_mc, norm_players_map, all_players)
            rest_h, is_b2b_h = get_team_b2b_info(home_t, team_l10_map, mc_gd_sel)
            rest_a, is_b2b_a = get_team_b2b_info(away_t, team_l10_map, mc_gd_sel)
            b2b_adj_h_val = -1.5 if is_b2b_h else 0.0
            b2b_adj_a_val = -2.2 if is_b2b_a else 0.0

            inj_h_eff = inj_h_val if aplicar_bajas_mc else 0.0
            inj_a_eff = inj_a_val if aplicar_bajas_mc else 0.0
            b2b_h_eff = b2b_adj_h_val if aplicar_bajas_mc else 0.0
            b2b_a_eff = b2b_adj_a_val if aplicar_bajas_mc else 0.0

            # Cabecera de partido unificada estilo props.cash (escudos, marcador proy, B2B, bajas ESPN, alerta Vegas)
            h_abbr_mc = full_to_abbr.get(home_t, home_t.split()[-1][:3].upper())
            a_abbr_mc = full_to_abbr.get(away_t, away_t.split()[-1][:3].upper())
            h_tid_mc = full_to_team_id.get(home_t) or abbr_to_team_id.get(h_abbr_mc)
            a_tid_mc = full_to_team_id.get(away_t) or abbr_to_team_id.get(a_abbr_mc)
            fmt_det = lambda dets: ", ".join([f"{d['estado']}: {d['jugador']} ({d['impacto']:+.1f})" for d in dets[:4]]) if dets else "sin bajas ≥15m"
            estado_adj_txt = "activo" if aplicar_bajas_mc else "desactivado"

            lg_avg_rtg = float(df_teams["OFF_RATING"].mean()) if "OFF_RATING" in df_teams.columns else None
            sim_h, sim_a, mean_h, mean_a, exp_pace = simular_partido_montecarlo_pro(
                h_hyb,
                a_hyb,
                league_avg_rtg=lg_avg_rtg,
                inj_adj_home=inj_h_eff,
                inj_adj_away=inj_a_eff,
                b2b_adj_home=b2b_h_eff,
                b2b_adj_away=b2b_a_eff,
            )

            margin = sim_h - sim_a
            totals = sim_h + sim_a
            margen_proy = mean_h - mean_a
            total_proy = mean_h + mean_a

            # Alerta amarilla de discrepancia extrema vs Vegas
            diff_sp_vegas = abs(margen_proy - (-float(spread_home)))
            diff_tot_vegas = abs(total_proy - float(linea_ou))
            vegas_alert_pills = []
            if diff_sp_vegas > 4.5:
                vegas_alert_pills.append(f"Margen {margen_proy:+.1f} vs Vegas {-spread_home:+.1f}")
            if diff_tot_vegas > 7.0:
                vegas_alert_pills.append(f"Total {total_proy:.1f} vs Vegas {linea_ou:.1f}")

            # Probabilidades crudas de simulación
            prob_home_raw = float(np.mean(margin > 0))
            prob_away_raw = 1.0 - prob_home_raw
            prob_cov_h_raw = float(np.mean((margin + spread_home) > 0))
            prob_cov_a_raw = float(np.mean((margin + spread_home) < 0))
            prob_over_raw = float(np.mean(totals > linea_ou))
            prob_under_raw = 1.0 - prob_over_raw

            # Cuotas de referencia y No-Vig del mercado
            odds_ml_a = float(selected_g_mc["ml_away"]) if selected_g_mc and selected_g_mc.get("ml_away", 0) > 1.05 else 0.0
            odds_sp_h = float(selected_g_mc["spread_home_odds"]) if selected_g_mc and selected_g_mc.get("spread_home_odds", 0) > 1.05 else 1.91
            odds_sp_a = float(selected_g_mc["spread_away_odds"]) if selected_g_mc and selected_g_mc.get("spread_away_odds", 0) > 1.05 else 1.91
            odds_ov = float(selected_g_mc["total_over_odds"]) if selected_g_mc and selected_g_mc.get("total_over_odds", 0) > 1.05 else 1.91
            odds_un = float(selected_g_mc["total_under_odds"]) if selected_g_mc and selected_g_mc.get("total_under_odds", 0) > 1.05 else 1.91

            nv_ml_h = calcular_novig_2way(cuota_ml_home, odds_ml_a if odds_ml_a > 1.05 else None)
            nv_sp_h = calcular_novig_2way(odds_sp_h, odds_sp_a)
            nv_ov = calcular_novig_2way(odds_ov, odds_un)

            # Compresión T4 anclada al mercado (T=2.5, 45% modelo + 55% no-vig)
            prob_home_t4 = comprimir_prob_mc_t4(prob_home_raw, nv_ml_h)
            prob_away_t4 = comprimir_prob_mc_t4(prob_away_raw, 1.0 - nv_ml_h)
            prob_cov_h_t4 = comprimir_prob_mc_t4(prob_cov_h_raw, nv_sp_h)
            prob_cov_a_t4 = comprimir_prob_mc_t4(prob_cov_a_raw, 1.0 - nv_sp_h)
            prob_over_t4 = comprimir_prob_mc_t4(prob_over_raw, nv_ov)
            prob_under_t4 = comprimir_prob_mc_t4(prob_under_raw, 1.0 - nv_ov)

            fair_odds_home_t4 = 1.0 / prob_home_t4 if prob_home_t4 > 0 else 99.0
            _, ev_ml_t4, stake_ml_t4 = calcular_ev_kelly(prob_home_t4, cuota_ml_home, bankroll, kelly_frac, max_stake=max_stake_val, flat_unit=flat_unit_val)

            logo_h_mc = f'<img src="https://cdn.nba.com/logos/nba/{int(h_tid_mc)}/global/L/logo.svg" style="width:36px;height:36px;object-fit:contain;" onerror="this.style.display=\'none\'">' if h_tid_mc else ""
            logo_a_mc = f'<img src="https://cdn.nba.com/logos/nba/{int(a_tid_mc)}/global/L/logo.svg" style="width:36px;height:36px;object-fit:contain;" onerror="this.style.display=\'none\'">' if a_tid_mc else ""
            b2b_pill_h = '<span class="pc-pill pc-pill-amber">🔋 B2B -1.5</span>' if is_b2b_h else f'<span class="pc-pill pc-pill-slate">{rest_h}d desc.</span>'
            b2b_pill_a = '<span class="pc-pill pc-pill-amber">🔋 B2B -2.2</span>' if is_b2b_a else f'<span class="pc-pill pc-pill-slate">{rest_a}d desc.</span>'
            vegas_badge_mc = (
                f'<span class="pc-pill pc-pill-amber">⚠️ Discrepancia Vegas: {html_escape(" · ".join(vegas_alert_pills))}</span>'
                if vegas_alert_pills else '<span class="pc-pill pc-pill-green">✅ Alineado a Vegas</span>'
            )
            ev_ml_col = "#22c55e" if ev_ml_t4 > 0 else "#ef4444"
            mode_tag_mc = "60% Temp + 40% L10" if usar_hibrido_l10 else "100% Temporada"

            mc_hero_html = f"""
            <div class="pc-hero-card">
              <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;padding-bottom:12px;border-bottom:1px solid rgba(148,163,184,0.16);margin-bottom:12px;">
                <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
                  {logo_h_mc}
                  <div>
                    <div style="color:#f8fafc;font-weight:900;font-size:1.1rem;">{html_escape(h_abbr_mc)} <span style="color:#94a3b8;font-size:0.78rem;font-weight:600;">(Loc)</span></div>
                    <div style="margin-top:2px;">{b2b_pill_h}</div>
                  </div>
                  <div class="pc-num" style="background:#182030;border:1px solid rgba(148,163,184,0.18);border-radius:10px;padding:6px 14px;font-size:1.42rem;font-weight:900;color:#ffffff;">
                    {mean_h:.1f} <span style="color:#64748b;font-size:1rem;">—</span> {mean_a:.1f}
                  </div>
                  <div>
                    <div style="color:#f8fafc;font-weight:900;font-size:1.1rem;">{html_escape(a_abbr_mc)} <span style="color:#94a3b8;font-size:0.78rem;font-weight:600;">(Vis)</span></div>
                    <div style="margin-top:2px;">{b2b_pill_a}</div>
                  </div>
                  {logo_a_mc}
                </div>
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                  <span class="pc-pill pc-pill-cyan">{mode_tag_mc} · Pace {exp_pace:.1f}</span>
                  {vegas_badge_mc}
                </div>
              </div>

              <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:12px;font-size:0.79rem;color:#cbd5e1;">
                <span class="pc-pill {'pc-pill-amber' if inj_h_val < 0 else 'pc-pill-slate'}">🩺 {html_escape(h_abbr_mc)} {inj_h_val:+.1f} pts ({html_escape(fmt_det(det_inj_h))})</span>
                <span class="pc-pill {'pc-pill-amber' if inj_a_val < 0 else 'pc-pill-slate'}">🩺 {html_escape(a_abbr_mc)} {inj_a_val:+.1f} pts ({html_escape(fmt_det(det_inj_a))})</span>
                <span class="pc-pill pc-pill-slate">Ajuste bajas/B2B: {estado_adj_txt}</span>
              </div>

              <div class="pc-sub-grid pc-cols-5">
                <div class="pc-kpi-tile">
                  <div class="pc-kpi-lbl">{html_escape(home_t.split()[-1])} (LOC)</div>
                  <div class="pc-kpi-val">{mean_h:.1f} pts</div>
                  <div class="pc-kpi-sub">T4 {prob_home_t4*100:.1f}% · Sim {prob_home_raw*100:.1f}%</div>
                </div>
                <div class="pc-kpi-tile">
                  <div class="pc-kpi-lbl">{html_escape(away_t.split()[-1])} (VIS)</div>
                  <div class="pc-kpi-val">{mean_a:.1f} pts</div>
                  <div class="pc-kpi-sub">T4 {prob_away_t4*100:.1f}% · Sim {prob_away_raw*100:.1f}%</div>
                </div>
                <div class="pc-kpi-tile">
                  <div class="pc-kpi-lbl">SPREAD LOC ({spread_home:+.1f})</div>
                  <div class="pc-kpi-val" style="color:#38bdf8;">T4 {prob_cov_h_t4*100:.1f}%</div>
                  <div class="pc-kpi-sub">Sim {prob_cov_h_raw*100:.1f}% · Margen {margen_proy:+.1f}</div>
                </div>
                <div class="pc-kpi-tile">
                  <div class="pc-kpi-lbl">TOTAL PROYECTADO</div>
                  <div class="pc-kpi-val">{total_proy:.1f} pts</div>
                  <div class="pc-kpi-sub">O {linea_ou}: T4 {prob_over_t4*100:.1f}% · Sim {prob_over_raw*100:.1f}%</div>
                </div>
                <div class="pc-kpi-tile">
                  <div class="pc-kpi-lbl">EV REAL ML LOC (T4)</div>
                  <div class="pc-kpi-val" style="color:{ev_ml_col};">{ev_ml_t4:+.1f}%</div>
                  <div class="pc-kpi-sub">Justa T4 {fair_odds_home_t4:.2f} · Stake {stake_ml_t4:.1f}</div>
                </div>
              </div>
            </div>
            """
            st.markdown(mc_hero_html, unsafe_allow_html=True)

            # Tabla completa de mercados del partido (Sim Cruda vs No-Vig vs Prob Real T4 vs EV Real T4)
            mc_mkt_rows = []
            for m_lbl, m_odds, m_raw, m_nv, m_t4 in [
                (f"{home_t} ML", cuota_ml_home, prob_home_raw, nv_ml_h, prob_home_t4),
                (f"{away_t} ML", odds_ml_a if odds_ml_a > 1.05 else None, prob_away_raw, 1.0 - nv_ml_h, prob_away_t4),
                (f"{home_t} {spread_home:+.1f}", odds_sp_h, prob_cov_h_raw, nv_sp_h, prob_cov_h_t4),
                (f"{away_t} {-spread_home:+.1f}", odds_sp_a, prob_cov_a_raw, 1.0 - nv_sp_h, prob_cov_a_t4),
                (f"OVER {linea_ou:.1f} Pts", odds_ov, prob_over_raw, nv_ov, prob_over_t4),
                (f"UNDER {linea_ou:.1f} Pts", odds_un, prob_under_raw, 1.0 - nv_ov, prob_under_t4),
            ]:
                if m_odds and m_odds > 1.05:
                    _, ev_row_t4, st_row_t4 = calcular_ev_kelly(m_t4, m_odds, bankroll, kelly_frac, max_stake=max_stake_val, flat_unit=flat_unit_val)
                    mc_mkt_rows.append({
                        "Mercado": m_lbl,
                        "Cuota": round(m_odds, 2),
                        "Prob Sim (Cruda)": f"{m_raw*100:.1f}%",
                        "No-Vig Vegas": f"{m_nv*100:.1f}%",
                        "Prob Real (T4)": f"{m_t4*100:.1f}%",
                        "EV Real (T4) %": round(ev_row_t4, 2),
                        "Stake (T4)": round(st_row_t4, 2),
                    })
            if mc_mkt_rows:
                st.markdown("##### 🎯 Evaluación Calibrada por Mercado (T4 = 45% MC Temp 2.5 + 55% Mercado No-Vig)")
                df_mc_mkts = pd.DataFrame(mc_mkt_rows)
                st.dataframe(
                    df_mc_mkts.style.map(color_ev_cell, subset=["EV Real (T4) %"]),
                    width="stretch",
                    hide_index=True,
                )

            g_left, g_right = st.columns(2)
            with g_left:
                fig_tot = go.Figure()
                fig_tot.add_trace(go.Histogram(x=totals, nbinsx=45, marker_color="#38bdf8", opacity=0.85))
                fig_tot.add_vline(x=linea_ou, line_dash="dash", line_color="#f59e0b", annotation_text=f"O/U {linea_ou}")
                fig_tot.update_layout(
                    title="Distribución de Puntos Totales",
                    template="plotly_dark",
                    paper_bgcolor="#131822",
                    plot_bgcolor="#131822",
                    height=320,
                    margin=dict(t=40, b=20),
                )
                st.plotly_chart(fig_tot, width="stretch")

            with g_right:
                fig_sp = go.Figure()
                fig_sp.add_trace(go.Histogram(x=margin, nbinsx=45, marker_color="#22c55e", opacity=0.85))
                fig_sp.add_vline(x=-spread_home, line_dash="dash", line_color="#f59e0b", annotation_text=f"Corte Spread {-spread_home:+.1f}")
                fig_sp.update_layout(
                    title="Distribución de Margen (Local - Visitante)",
                    template="plotly_dark",
                    paper_bgcolor="#131822",
                    plot_bgcolor="#131822",
                    height=320,
                    margin=dict(t=40, b=20),
                )
                st.plotly_chart(fig_sp, width="stretch")

            st.markdown("##### 📊 Desglose Ratings: Temporada vs. Forma Reciente (L10) vs. Híbrido (60/40)")
            comp = pd.DataFrame({
                "Métrica": [
                    "Récord (W-L)",
                    "Offensive Rating (Temp / L10 / Híb)",
                    "Defensive Rating (Temp / L10 / Híb)",
                    "Net Rating (Temp / L10 / Híb)",
                    "Pace (Temp / L10 / Híb)",
                    "Descanso / B2B",
                    "Ajuste Bajas ESPN",
                ],
                home_t: [
                    f"{h_hyb['W']}-{h_hyb['L']}",
                    f"{h_hyb['OFF_SEASON']:.1f} / {h_hyb['OFF_L10']:.1f} → {h_hyb['OFF_RATING']:.1f}",
                    f"{h_hyb['DEF_SEASON']:.1f} / {h_hyb['DEF_L10']:.1f} → {h_hyb['DEF_RATING']:.1f}",
                    f"{h_hyb['NET_SEASON']:+.1f} / {h_hyb['NET_L10']:+.1f} → {h_hyb['NET_RATING']:+.1f}",
                    f"{h_hyb['PACE_SEASON']:.1f} / {h_hyb['PACE_L10']:.1f} → {h_hyb['PACE']:.1f}",
                    "B2B (-1.5 pts)" if is_b2b_h else (f"{rest_h} días" if rest_h is not None else "N/A"),
                    f"{inj_h_val:+.1f} pts ({len(det_inj_h)} bajas ≥15m)",
                ],
                away_t: [
                    f"{a_hyb['W']}-{a_hyb['L']}",
                    f"{a_hyb['OFF_SEASON']:.1f} / {a_hyb['OFF_L10']:.1f} → {a_hyb['OFF_RATING']:.1f}",
                    f"{a_hyb['DEF_SEASON']:.1f} / {a_hyb['DEF_L10']:.1f} → {a_hyb['DEF_RATING']:.1f}",
                    f"{a_hyb['NET_SEASON']:+.1f} / {a_hyb['NET_L10']:+.1f} → {a_hyb['NET_RATING']:+.1f}",
                    f"{a_hyb['PACE_SEASON']:.1f} / {a_hyb['PACE_L10']:.1f} → {a_hyb['PACE']:.1f}",
                    "B2B (-2.2 pts)" if is_b2b_a else (f"{rest_a} días" if rest_a is not None else "N/A"),
                    f"{inj_a_val:+.1f} pts ({len(det_inj_a)} bajas ≥15m)",
                ],
            })
            st.dataframe(comp, width="stretch", hide_index=True)

            with st.expander("➕ Registrar apuesta de partido (Monte Carlo) en Mi Bankroll"):
                mc_bet_opts = [
                    (f"{home_t} ML", "ML", home_t, None, float(cuota_ml_home)),
                    (f"{away_t} ML", "ML", away_t, None, float(selected_g_mc["ml_away"]) if selected_g_mc and selected_g_mc.get("ml_away", 0) > 1.05 else 1.90),
                    (f"{home_t} {spread_home:+.1f}", "SPREAD", home_t, float(spread_home), float(selected_g_mc["spread_home_odds"]) if selected_g_mc and selected_g_mc.get("spread_home_odds", 0) > 1.05 else 1.91),
                    (f"OVER {linea_ou:.1f} Pts ({away_t.split()[-1]} @ {home_t.split()[-1]})", "TOTAL", "OVER", float(linea_ou), float(selected_g_mc["total_over_odds"]) if selected_g_mc and selected_g_mc.get("total_over_odds", 0) > 1.05 else 1.91),
                    (f"UNDER {linea_ou:.1f} Pts ({away_t.split()[-1]} @ {home_t.split()[-1]})", "TOTAL", "UNDER", float(linea_ou), float(selected_g_mc["total_under_odds"]) if selected_g_mc and selected_g_mc.get("total_under_odds", 0) > 1.05 else 1.91),
                ]
                mc_s1, mc_s2, mc_s3, mc_s4, mc_s5 = st.columns([2.4, 1, 1, 0.7, 1])
                mc_choice_idx = mc_s1.selectbox("Mercado del partido", range(len(mc_bet_opts)), format_func=lambda i: mc_bet_opts[i][0], key="mc_reg_choice")
                sel_mc_lbl, sel_mc_mtype, sel_mc_side, sel_mc_line, def_mc_odds = mc_bet_opts[mc_choice_idx]
                cuota_mc_reg = mc_s2.number_input("Cuota", min_value=1.05, value=round(float(def_mc_odds), 2), step=0.05, key="mc_reg_odds")
                stake_mc_reg = mc_s3.number_input("Stake", min_value=0.5, value=round(min(unidad_val, max_stake_val), 2), step=0.5, key="mc_reg_stake")
                es_test_mc = mc_s4.checkbox("Test", value=False, key="mc_is_test", help="Marca como apuesta de prueba.")
                if mc_s5.button("Guardar MC", width="stretch", key="btn_save_mc_bet"):
                    mc_comm = (selected_g_mc.get("commence_time") or selected_g_mc.get("commence")) if selected_g_mc else None
                    mc_gd = utc_to_nba_date(mc_comm) if mc_comm else (datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d")
                    guardar_apuesta(
                        "Partido (MC)",
                        sel_mc_lbl,
                        cuota_mc_reg,
                        stake_mc_reg,
                        game_date=mc_gd,
                        commence_time_utc=mc_comm,
                        team_home=home_t,
                        team_away=away_t,
                        market_type=sel_mc_mtype,
                        side=sel_mc_side,
                        line=sel_mc_line,
                        is_test=int(es_test_mc),
                    )
                    st.success(f"Guardado en Mi Bankroll: {sel_mc_lbl}")

# ==========================================================
# TAB 7: PARLAYS Y ESCALERA
# ==========================================================
with tab7:
    col_par, col_esc = st.columns(2)
    with col_par:
        st.subheader("🎟️ Calculadora de Parlays (+EV)")
        num_legs = st.slider("Cantidad de patas", 2, 6, 3)
        monto_p = st.number_input("Monto del Parlay", min_value=1.0, value=round(unidad_val, 1), step=5.0)
        cuota_tot, prob_tot = 1.0, 1.0
        desc_legs = []

        for i in range(num_legs):
            p1, p2, p3 = st.columns([2, 1, 1])
            txt = p1.text_input(f"Pata #{i+1}", placeholder="Ej: Jokic +9.5 REB", key=f"p_txt_{i}")
            c_i = p2.number_input(f"Cuota #{i+1}", min_value=1.01, value=1.50, step=0.05, key=f"p_c_{i}")
            pr_i = p3.number_input(f"Prob% #{i+1}", min_value=1.0, max_value=99.0, value=72.0, step=1.0, key=f"p_pr_{i}")
            cuota_tot *= c_i
            prob_tot *= (pr_i / 100.0)
            if txt:
                desc_legs.append(txt)

        _, ev_parlay, stake_par = calcular_ev_kelly(prob_tot, cuota_tot, bankroll, kelly_frac, max_stake=max_stake_val, flat_unit=flat_unit_val)
        pm1, pm2 = st.columns(2)
        pm1.metric("Cuota Combinada", f"{cuota_tot:.2f}", f"Retorno: {monto_p * cuota_tot:.2f}")
        pm2.metric("Prob. Real / EV", f"{prob_tot*100:.1f}%", f"EV: {ev_parlay:+.1f}%")

        es_test_parlay = st.checkbox("Marcar Parlay como test", value=False, key="parlay_is_test")
        if st.button("Guardar Parlay en Bankroll", width="stretch"):
            nombre_p = " + ".join(desc_legs) if desc_legs else f"Parlay {num_legs} patas"
            guardar_apuesta(
                "Parlay",
                nombre_p,
                round(cuota_tot, 2),
                monto_p,
                game_date=(datetime.now(timezone.utc) - timedelta(hours=5)).strftime("%Y-%m-%d"),
                market_type="PARLAY",
                is_test=int(es_test_parlay),
            )
            st.success("Parlay guardado en Mi Bankroll.")

    with col_esc:
        st.subheader("🪜 Simulador de Reto Escalera")
        inicio_esc = st.number_input("Monto Inicial", min_value=5.0, value=15.0, step=5.0)
        cuota_esc = st.number_input("Cuota promedio por paso", min_value=1.10, value=1.50, step=0.05)
        pasos_esc = st.slider("Número de días / pasos", 3, 10, 5)
        prob_paso = st.slider("Acierto estimado por fija (%)", 50, 90, 72)

        filas_esc = []
        saldo = inicio_esc
        for paso in range(1, pasos_esc + 1):
            retorno = saldo * cuota_esc
            prob_acum = ((prob_paso / 100.0) ** paso) * 100
            filas_esc.append({
                "Paso": f"Día {paso}",
                "Apuesta": round(saldo, 2),
                "Retorno": round(retorno, 2),
                "Ganancia Neta": round(retorno - inicio_esc, 2),
                "Prob. Llegar": f"{prob_acum:.1f}%"
            })
            saldo = retorno
        st.dataframe(pd.DataFrame(filas_esc), width="stretch", hide_index=True)

# ==========================================================
# TAB 8: BANKROLL, ANALYTICS Y EXPORTACIÓN CSV (SQLITE LOCAL)
# ==========================================================
with tab8:
    b_hdr_l, b_hdr_r = st.columns([2.6, 1.4])
    b_hdr_l.subheader("📊 Control de Bankroll, Unidades y Analytics de ROI")
    if b_hdr_r.button("🔄 Calificar mis apuestas pendientes (NBA.com gratis)", width="stretch", key="btn_grade_user_bets"):
        with st.spinner("Consultando resultados oficiales en NBA.com (0 créditos de cuotas)..."):
            res_u = grade_user_bets(
                db_path=DB_PATH,
                season=season_sel,
                fetch_nba_api=True,
                dry_run=False,
            )
        st.session_state["last_user_grade_msg"] = res_u["message"]
        st.rerun()

    if st.session_state.get("last_user_grade_msg"):
        st.info(f"🏀 **Autocalificador NBA.com:** {st.session_state.pop('last_user_grade_msg')}")

    st.caption(
        "🔒 **Modo Auditoría activo:** los resultados de apuestas estructuradas (`PROP`, `ML`, `SPREAD`, `TOTAL`) "
        "solo los escribe `nba_api`. No se pueden alterar resultados a mano ni eliminar apuestas cerradas o de partidos ya iniciados."
    )

    df_bets = cargar_apuestas()
    df_pending_today = filter_today_pending_bets(df_bets)

    # ==========================================================
    # SEGUIMIENTO EN VIVO DE APUESTAS PENDIENTES DE HOY (0 CRÉDITOS)
    # ==========================================================
    if not df_pending_today.empty:
        with st.container(border=True):
            lv_h1, lv_h2, lv_h3, lv_h4 = st.columns([2.0, 1.35, 1.15, 1.15])
            lv_h1.markdown(f"#### 📡 Seguimiento en Vivo ({len(df_pending_today)} pendientes hoy)")
            live_view_mode = lv_h2.radio(
                "Vista",
                ["Tarjetas props.cash", "Tabla"],
                horizontal=True,
                label_visibility="collapsed",
                key="tab8_live_view_mode_v2",
            )
            auto_60s = lv_h3.checkbox(
                "Auto-actualizar 60s",
                value=False,
                key="tab8_live_auto_60s",
                help="Actualiza automáticamente cada 60s SOLO mientras haya partidos en juego (nba_api.live gratis).",
            )
            if lv_h4.button("🔄 Actualizar en Vivo", width="stretch", key="btn_refresh_live_bets"):
                fetch_live_nba_scoreboard.clear()
                fetch_live_nba_boxscore.clear()

            live_run_every = 60 if (auto_60s and st.session_state.get("tab8_live_has_active", True)) else None

            @st.fragment(run_every=live_run_every)
            def _render_live_bets_section():
                df_p_live_now = filter_today_pending_bets(cargar_apuestas())
                if df_p_live_now.empty:
                    st.caption("No quedan apuestas pendientes para hoy.")
                    return

                live_rows, has_active, has_final, upd_bo, live_err = build_live_bets_snapshot(df_p_live_now)
                st.session_state["tab8_live_has_active"] = bool(has_active)

                if live_err:
                    st.warning(f"⚠️ {live_err}")

                if upd_bo:
                    auto_lbl = (
                        " · ⏱️ Auto-refresh 60s activo"
                        if (auto_60s and has_active)
                        else (" · ⏸️ Auto-refresh en pausa (sin partidos en juego)" if auto_60s else "")
                    )
                    st.caption(f"🏀 Fuente: `nba_api.live` (`ScoreBoard` + `BoxScore` · 0 créditos API) · Actualizado: **{upd_bo} BO**{auto_lbl}")

                if not live_rows:
                    return

                if live_view_mode == "Tabla":
                    df_lv = pd.DataFrame([
                        {
                            "ID": r["id"],
                            "Partido": r["partido"],
                            "Marcador": r["marcador"],
                            "Estado / Reloj": r["reloj"],
                            "Jugador / Equipo": r["entidad"],
                            "Pick": r["mercado"],
                            "En Vivo": r["valor_vivo"],
                            "Falta / Margen": r["margen_txt"],
                            "Estado": r["semaforo"],
                        }
                        for r in live_rows
                    ])
                    st.dataframe(df_lv, width="stretch", hide_index=True, key="tab8_live_table")
                else:
                    render_live_props_cash_html(live_rows)

                if has_final:
                    st.info(
                        "🏁 **Partido finalizado detectado:** ya puedes pulsar **🔄 Calificar mis apuestas pendientes (NBA.com gratis)** "
                        "arriba para cerrar oficialmente el resultado en Modo Auditoría."
                    )

            _render_live_bets_section()

    if df_bets.empty:
        st.info("Aún no tienes apuestas registradas. Guarda una desde Top Picks, el Escáner, Player Props, Monte Carlo o Parlays.")
    else:
        for num_col in ["cuota", "stake", "ganancia_neta"]:
            df_bets[num_col] = pd.to_numeric(df_bets[num_col], errors="coerce").fillna(0.0)
        if "actual_value" in df_bets.columns:
            df_bets["actual_value"] = pd.to_numeric(df_bets["actual_value"], errors="coerce")
        if "line" in df_bets.columns:
            df_bets["line"] = pd.to_numeric(df_bets["line"], errors="coerce")

        cerradas = df_bets[df_bets["estado"].isin(["Ganada", "Perdida"])]
        pushes = df_bets[df_bets["estado"].isin(["Push", "Nula"])]
        total_apostado = cerradas["stake"].sum()
        ganancia_neta = cerradas["ganancia_neta"].sum()
        roi = (ganancia_neta / total_apostado * 100) if total_apostado > 0 else 0.0
        win_rate = (len(cerradas[cerradas["estado"] == "Ganada"]) / len(cerradas) * 100) if len(cerradas) > 0 else 0.0
        unidades_netas = ganancia_neta / unidad_val if unidad_val > 0 else 0.0

        wr_sub = f"{len(cerradas)} cerradas" + (f" · {len(pushes)} Push" if len(pushes) > 0 else "")
        n_pend_all = len(df_bets[df_bets["estado"] == "Pendiente"])
        avg_odds_closed = f"{cerradas['cuota'].mean():.2f}" if not cerradas.empty else "0.00"
        gan_col = "#22c55e" if ganancia_neta >= 0 else "#ef4444"
        roi_col = "#22c55e" if roi >= 0 else "#ef4444"
        wr_col = "#22c55e" if win_rate >= 52.4 else ("#f59e0b" if win_rate >= 48.0 else "#ef4444")

        st.markdown(
            f"""
            <div class="pc-sub-grid pc-cols-5" style="margin:8px 0 14px 0;">
              <div class="pc-kpi-tile" style="border-top:2px solid {gan_col};">
                <div class="pc-kpi-lbl">GANANCIA NETA</div>
                <div class="pc-kpi-val" style="color:{gan_col};">{ganancia_neta:+.2f}</div>
                <div class="pc-kpi-sub">{unidades_netas:+.2f} U</div>
              </div>
              <div class="pc-kpi-tile" style="border-top:2px solid {roi_col};">
                <div class="pc-kpi-lbl">ROI REAL</div>
                <div class="pc-kpi-val" style="color:{roi_col};">{roi:+.1f}%</div>
                <div class="pc-kpi-sub">Apostado: {total_apostado:.1f}</div>
              </div>
              <div class="pc-kpi-tile" style="border-top:2px solid {wr_col};">
                <div class="pc-kpi-lbl">WIN RATE</div>
                <div class="pc-kpi-val" style="color:{wr_col};">{win_rate:.1f}%</div>
                <div class="pc-kpi-sub">{wr_sub}</div>
              </div>
              <div class="pc-kpi-tile" style="border-top:2px solid #38bdf8;">
                <div class="pc-kpi-lbl">CUOTA PROM.</div>
                <div class="pc-kpi-val" style="color:#38bdf8;">{avg_odds_closed}</div>
                <div class="pc-kpi-sub">Cerradas</div>
              </div>
              <div class="pc-kpi-tile" style="border-top:2px solid #f59e0b;">
                <div class="pc-kpi-lbl">PENDIENTES</div>
                <div class="pc-kpi-val" style="color:#f59e0b;">{n_pend_all}</div>
                <div class="pc-kpi-sub">Abiertas</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not cerradas.empty:
            ch_l, ch_r = st.columns([1.4, 1.3])
            with ch_l:
                evol = cerradas.sort_values("id", ascending=True).reset_index(drop=True)
                evol["Pick #"] = range(1, len(evol) + 1)
                evol["Acumulado"] = evol["ganancia_neta"].cumsum()
                hover_txt = [
                    f"Pick #{int(r['Pick #'])} (ID {int(r['id'])})<br>{r['fecha']}<br>{r['seleccion']}<br>"
                    f"Resultado: {r['estado']} ({r['ganancia_neta']:+.2f})<br>Acumulado: {r['Acumulado']:+.2f}"
                    for _, r in evol.iterrows()
                ]
                fig_roi = go.Figure()
                fig_roi.add_trace(go.Scatter(
                    x=evol["Pick #"],
                    y=evol["Acumulado"],
                    mode="lines+markers",
                    line=dict(color="#22c55e", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(34, 197, 94, 0.12)",
                    text=hover_txt,
                    hovertemplate="%{text}<extra></extra>",
                ))
                fig_roi.add_hline(y=0, line_dash="dot", line_color="#64748b")
                fig_roi.update_layout(
                    title="Evolución de Ganancias Netas (por Pick)",
                    xaxis_title="Pick # (orden cronológico)",
                    yaxis_title="Ganancia Acumulada",
                    template="plotly_dark",
                    paper_bgcolor="#131822",
                    plot_bgcolor="#131822",
                    height=320,
                    margin=dict(t=40, b=35),
                )
                st.plotly_chart(fig_roi, width="stretch")

            with ch_r:
                st.markdown("##### Rendimiento por Tipo")
                resumen_tipo = cerradas.groupby("tipo").agg(
                    Picks=("id", "count"),
                    Apostado=("stake", "sum"),
                    Ganancia=("ganancia_neta", "sum")
                ).reset_index()
                resumen_tipo["ROI %"] = (resumen_tipo["Ganancia"] / resumen_tipo["Apostado"] * 100).round(1)
                st.dataframe(resumen_tipo, width="stretch", hide_index=True)

        csv_data = df_bets.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Exportar Historial a CSV", data=csv_data, file_name="historial_apuestas_nba.csv", mime="text/csv")

        # Tabla transparente con Valor Real y Fuente (nba_api / legacy)
        display_col_map = [
            ("id", "ID"),
            ("fecha", "Fecha Registro"),
            ("game_date", "Fecha Partido"),
            ("tipo", "Tipo"),
            ("market_type", "Mercado"),
            ("seleccion", "Selección"),
            ("line", "Línea"),
            ("cuota", "Cuota"),
            ("stake", "Stake"),
            ("actual_value", "Valor Real"),
            ("estado", "Resultado"),
            ("ganancia_neta", "Ganancia Neta"),
            ("graded_source", "Fuente"),
        ]
        avail_src = [c for c, _ in display_col_map if c in df_bets.columns]
        rename_dict = {c: lbl for c, lbl in display_col_map if c in df_bets.columns}
        df_bets_view = df_bets[avail_src].rename(columns=rename_dict).copy()
        if "Fuente" in df_bets_view.columns:
            df_bets_view["Fuente"] = df_bets_view["Fuente"].fillna("pendiente")
        st.dataframe(df_bets_view, width="stretch", hide_index=True)

        # Panel de Modo Auditoría (anti-trampa)
        st.markdown("##### 🔒 Gestión de Apuestas (Modo Auditoría)")
        bet_ids = df_bets["id"].tolist()
        a1, a2, a3 = st.columns([1.2, 2.8, 1.2])
        id_sel = a1.selectbox("ID de apuesta", bet_ids, key="audit_bet_id")
        fila_sel = df_bets[df_bets["id"] == id_sel].iloc[0]
        fila_dict = fila_sel.to_dict()
        del_ok, del_reason = can_delete_user_bet(fila_dict)
        mtype_sel = str(fila_dict.get("market_type") or "").upper()
        estado_sel = str(fila_dict.get("estado") or "Pendiente")

        a2.markdown(
            f"**#{int(id_sel)}** · `{fila_sel['seleccion']}` · Estado: **{estado_sel}** · Fuente: `{fila_dict.get('graded_source') or 'pendiente'}`  \n"
            f"{'🟢' if del_ok else '🔒'} {del_reason}"
        )
        if a3.button("🗑️ Eliminar", width="stretch", disabled=not del_ok, key="btn_audit_delete"):
            ok_del, msg_del = eliminar_apuesta(id_sel)
            if ok_del:
                st.toast(msg_del)
                st.rerun()
            else:
                st.error(msg_del)

        # Solo los Parlays multi-pata en texto libre (no estructurados por stat único) permiten cierre manual cuando están Pendiente
        if estado_sel == "Pendiente" and mtype_sel == "PARLAY":
            st.caption("ℹ️ Los parlays combinados en texto libre no se autocalifican por una única stat; puedes cerrar este parlay manualmente:")
            p_m1, p_m2 = st.columns([2, 1])
            est_parlay = p_m1.selectbox("Resultado del Parlay", ["Ganada", "Perdida", "Push"], key="parlay_manual_state")
            if p_m2.button("Cerrar Parlay", width="stretch", key="btn_close_parlay"):
                ok_p, msg_p = actualizar_estado_apuesta(id_sel, est_parlay, fila_sel["cuota"], fila_sel["stake"])
                if ok_p:
                    st.toast(msg_p)
                    st.rerun()
                else:
                    st.error(msg_p)

    # ==========================================================
    # SEGUIMIENTO REAL DEL MODELO (TABLA predicciones_reales)
    # ==========================================================
    st.markdown("---")
    st.subheader("🎯 Seguimiento Real del Modelo vs. Líneas de Mercado (`predicciones_reales`)")

    lt1, lt2, lt3, lt4 = st.columns([1.2, 1.5, 1.5, 1.6])
    filtro_modelo_live = lt1.selectbox(
        "Versión de modelo",
        ["Todos", ML_MODEL_VERSION, "heuristico_v3.3"],
        index=0,
        key="live_tracker_model_filter",
    )
    solo_principales_live = lt2.checkbox(
        "✅ Solo líneas principales (2-Way, 1.75–2.30)",
        value=True,
        key="live_only_main_lines",
        help="Filtra a líneas 2-Way con cuotas Over y Under entre 1.75 y 2.30 (descarta alternativas extremas).",
    )
    solo_banda_live = lt3.checkbox(
        "🎯 Solo Banda Óptima (58%–72%)",
        value=False,
        key="live_only_optimal_band",
        help="Filtra KPIs y tablas al rango de confianza rentable 58%–72%.",
    )
    if lt4.button("🔄 Calificar partidos finalizados (NBA.com gratis)", width="stretch", key="btn_grade_live"):
        with st.spinner("Descargando box scores oficiales de NBA.com y calificando pendientes..."):
            df_season_box = get_all_season_player_gamelogs(season_sel)
            res_grade = grade_pending_predictions(
                db_path=DB_PATH,
                df_gamelogs=df_season_box,
                season=season_sel,
                fetch_nba_api=df_season_box.empty,
            )
            res_user = grade_user_bets(
                db_path=DB_PATH,
                df_player_gamelogs=df_season_box,
                season=season_sel,
                fetch_nba_api=True,
                dry_run=False,
            )
        st.session_state["last_user_grade_msg"] = f"{res_grade['message']} | Mis apuestas: {res_user['message']}"
        st.rerun()

    perf_live = compute_live_performance(
        db_path=DB_PATH,
        model_version=filtro_modelo_live,
        only_main_lines=solo_principales_live,
        min_odds=1.75,
        max_odds=2.30,
        min_prob_band=0.58 if solo_banda_live else None,
        max_prob_band=0.72 if solo_banda_live else None,
    )
    s_live = perf_live["summary"]

    if s_live.get("n_total", 0) == 0:
        st.info(
            "Aún no hay predicciones registradas en `predicciones_reales`. "
            "Ejecuta *Top Picks del Día* o el *Escáner por Partido* (con el guardado automático activo) "
            "para empezar a acumular historial real sin consumir créditos extra."
        )
    else:
        n_days = int(s_live.get("n_graded_days", 0))
        meta_days = 30
        faltan_days = max(0, meta_days - n_days)
        st.markdown(
            f"**📅 Progreso hacia recalibración Platt en mercado real:** **{n_days} / {meta_days} jornadas independientes calificadas** "
            + ("✅ *(Meta alcanzada: ya puedes recalibrar Platt contra mercado real)*" if faltan_days == 0 else f"*(faltan {faltan_days} jornadas para evitar overfitting diario)*")
        )
        st.progress(min(1.0, n_days / float(meta_days)))

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Registradas", f"{s_live['n_total']}", f"Pendientes: {s_live['n_pending']}", delta_color="off")
        k2.metric("Calificadas", f"{s_live['n_graded']}", f"{n_days} jornadas", delta_color="off")
        if s_live["n_graded"] > 0:
            k3.metric("MAE / Bias", f"{s_live['mae']:.2f}", f"Bias: {s_live['bias']:+.2f}", delta_color="off")
            k4.metric("ECE Real", f"{s_live['ece']:.4f}", f"Hit OVER: {s_live['hit_rate_over']*100:.1f}%", delta_color="off")
            k5.metric("Hit Rate (+EV)", f"{s_live['bet_hit_rate']*100:.1f}%", f"{s_live['bet_n']} bets", delta_color="off")
            k6.metric("ROI Real (+EV)", f"{s_live['roi_pct']:+.2f}%", f"{s_live['profit_1u']:+.2f} U", delta_color="normal")

            b_opt = s_live.get("band_58_72")
            if b_opt and b_opt.get("n_bets", 0) > 0:
                st.caption("🎯 **Resumen paralelo — Banda Óptima (Prob Modelo 58%–72%, cuotas reales):**")
                bo1, bo2, bo3, bo4 = st.columns(4)
                bo1.metric("Bets Banda 58%–72%", f"{b_opt['n_bets']}", f"Avg Prob: {b_opt['avg_prob']*100:.1f}%", delta_color="off")
                bo2.metric("Hit Rate (58%–72%)", f"{b_opt['hit_rate']*100:.1f}%", delta_color="off")
                bo3.metric("ROI Real (58%–72%)", f"{b_opt['roi_pct']:+.2f}%", f"{b_opt['profit_1u']:+.2f} U", delta_color="normal")
                bo4.metric("Profit 1U (58%–72%)", f"{b_opt['profit_1u']:+.2f} U", delta_color="off")

            if not perf_live["by_stat"].empty:
                st.markdown("##### 📈 Rendimiento Real por Stat")
                st.dataframe(perf_live["by_stat"], width="stretch", hide_index=True)

            if not perf_live["by_threshold"].empty:
                st.markdown("##### 🎚️ Rendimiento Real por Umbral de Confianza (Cuotas Reales)")
                st.dataframe(perf_live["by_threshold"], width="stretch", hide_index=True)

            if "by_date" in perf_live and not perf_live["by_date"].empty:
                with st.expander(f"📅 Desglose por Jornada Independiente ({n_days} días calificados)"):
                    st.dataframe(perf_live["by_date"], width="stretch", hide_index=True)
        else:
            st.info(f"Tienes **{s_live['n_pending']}** predicciones guardadas esperando a que terminen los partidos. Pulsa **🔄 Calificar partidos finalizados** al día siguiente.")

        with st.expander("📋 Ver últimas predicciones reales registradas"):
            df_live_show = perf_live["df"].head(200)
            st.dataframe(df_live_show, width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Exportar predicciones_reales a CSV",
                data=perf_live["df"].to_csv(index=False).encode("utf-8"),
                file_name="predicciones_reales_nba.csv",
                mime="text/csv",
                key="dl_pred_reales_csv",
            )
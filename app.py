import base64
import gzip
import io
import json
import math
import os
import re
import sqlite3
import unicodedata
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from nba_api.live.nba.endpoints import scoreboard
from nba_api.stats.endpoints import leaguedashteamstats, leaguegamelog
from nba_api.stats.static import players, teams

# --- CONFIGURACIÓN GENERAL ---
st.set_page_config(
    page_title="NBA Quant Analyzer v3.5 Pro",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    div[data-testid="stMetricValue"] { font-size: 1.50rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ==========================================================
# PROTECCIÓN CON CONTRASEÑA (EVITA GASTO DE API POR TERCEROS)
# ==========================================================
def check_app_password():
    try:
        pwd_real = str(st.secrets.get("APP_PASSWORD", "")).strip()
    except Exception:
        pwd_real = ""
    if not pwd_real:
        return  # Si no configuraste APP_PASSWORD en Secrets, entra directo
    if st.session_state.get("auth_ok"):
        return

    st.title("🔒 NBA Quant Analyzer Pro")
    st.caption("Acceso privado para proteger tu Bankroll y tu cuota mensual de API.")
    with st.form("login_form"):
        pwd_in = st.text_input("Contraseña de acceso", type="password")
        entrar = st.form_submit_button("Entrar", type="primary")
    if entrar:
        if pwd_in == pwd_real:
            st.session_state["auth_ok"] = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()

check_app_password()

try:
    DEFAULT_API_KEY = str(st.secrets.get("SGO_API_KEY", "")).strip()
except Exception:
    DEFAULT_API_KEY = ""

DB_PATH = "apuestas_nba.db"
CACHE_ODDS_GAMES_FILE = "cache_odds_games.json"
CACHE_SGO_EVENTS_FILE = "cache_sgo_events.json"
SGO_MONTHLY_LIMIT = 2500
REFRESH_COOLDOWN_MIN = 45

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
    if not name:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(name))
    no_accents = "".join(c for c in nfkd if not unicodedata.combining(c))
    clean = re.sub(r"[^a-z0-9\s]", "", no_accents.lower())
    suffixes = {"jr", "sr", "ii", "iii", "iv", "v"}
    tokens = [t for t in clean.split() if t not in suffixes]
    return " ".join(tokens)

def parse_minutes(val):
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
    if df_p.empty or "GAME_DATE_DT" not in df_p.columns:
        return None, False
    last_dt = df_p["GAME_DATE_DT"].dropna().max()
    if pd.isna(last_dt):
        return None, False
    hoy = pd.Timestamp(datetime.now().date())
    dias = int((hoy - last_dt.normalize()).days) - 1
    es_b2b = (dias == 0)
    return max(0, dias), es_b2b

def minutos_desde_actualizacion(updated_at_str):
    if not updated_at_str:
        return 9999
    try:
        dt = datetime.strptime(updated_at_str, "%Y-%m-%d %H:%M")
        return max(0, int((datetime.now() - dt).total_seconds() // 60))
    except Exception:
        return 9999

# ==========================================================
# BASE DE DATOS HÍBRIDA: SUPABASE (NUBE) + SQLITE (LOCAL)
# ==========================================================
def get_supabase_config():
    try:
        url = str(st.secrets.get("SUPABASE_URL", "")).strip().rstrip("/")
        if url.endswith("/rest/v1"):
            url = url[:-8]
        key = str(st.secrets.get("SUPABASE_KEY", "")).strip()
        if url and key:
            return url, key
    except Exception:
        pass
    return None, None

def supabase_headers(key, prefer="return=representation"):
    headers = {
        "apikey": key,
        "Content-Type": "application/json",
        "Prefer": prefer,
    }
    if key.startswith("eyJ"):
        headers["Authorization"] = f"Bearer {key}"
    return headers

def init_db():
    if get_supabase_config()[0]:
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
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
    """)
    conn.commit()
    conn.close()

def guardar_apuesta(tipo, seleccion, cuota, stake):
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    url, key = get_supabase_config()
    if url:
        payload = {
            "fecha": fecha,
            "tipo": tipo,
            "seleccion": seleccion,
            "cuota": float(cuota),
            "stake": float(stake),
            "estado": "Pendiente",
            "ganancia_neta": 0.0,
        }
        try:
            resp = requests.post(f"{url}/rest/v1/apuestas", headers=supabase_headers(key), json=payload, timeout=15)
            if resp.status_code not in (200, 201):
                st.error(f"Error guardando en Supabase ({resp.status_code}): {resp.text}")
        except Exception as e:
            st.error(f"Error de conexión con Supabase: {e}")
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute(
        "INSERT INTO apuestas (fecha, tipo, seleccion, cuota, stake, estado, ganancia_neta) VALUES (?, ?, ?, ?, ?, 'Pendiente', 0.0)",
        (fecha, tipo, seleccion, float(cuota), float(stake)),
    )
    conn.commit()
    conn.close()

def actualizar_estado_apuesta(bet_id, nuevo_estado, cuota, stake):
    if nuevo_estado == "Ganada":
        ganancia = round(float(stake) * (float(cuota) - 1.0), 2)
    elif nuevo_estado == "Perdida":
        ganancia = round(-float(stake), 2)
    else:
        ganancia = 0.0
    url, key = get_supabase_config()
    if url:
        try:
            resp = requests.patch(
                f"{url}/rest/v1/apuestas",
                headers=supabase_headers(key),
                params={"id": f"eq.{int(bet_id)}"},
                json={"estado": nuevo_estado, "ganancia_neta": ganancia},
                timeout=15,
            )
            if resp.status_code not in (200, 204):
                st.error(f"Error actualizando en Supabase ({resp.status_code}): {resp.text}")
        except Exception as e:
            st.error(f"Error de conexión con Supabase: {e}")
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("UPDATE apuestas SET estado = ?, ganancia_neta = ? WHERE id = ?", (nuevo_estado, ganancia, int(bet_id)))
    conn.commit()
    conn.close()

def eliminar_apuesta(bet_id):
    url, key = get_supabase_config()
    if url:
        try:
            resp = requests.delete(
                f"{url}/rest/v1/apuestas",
                headers=supabase_headers(key),
                params={"id": f"eq.{int(bet_id)}"},
                timeout=15,
            )
            if resp.status_code not in (200, 204):
                st.error(f"Error eliminando en Supabase ({resp.status_code}): {resp.text}")
        except Exception as e:
            st.error(f"Error de conexión con Supabase: {e}")
        return
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM apuestas WHERE id = ?", (int(bet_id),))
    conn.commit()
    conn.close()

def cargar_apuestas():
    cols = ["id", "fecha", "tipo", "seleccion", "cuota", "stake", "estado", "ganancia_neta"]
    url, key = get_supabase_config()
    if url:
        try:
            resp = requests.get(
                f"{url}/rest/v1/apuestas",
                headers=supabase_headers(key),
                params={"select": "*", "order": "id.desc"},
                timeout=15,
            )
            if resp.status_code == 200:
                data = resp.json()
                return pd.DataFrame(data) if data else pd.DataFrame(columns=cols)
            st.error(f"Error leyendo Supabase ({resp.status_code}): {resp.text}")
            return pd.DataFrame(columns=cols)
        except Exception as e:
            st.error(f"No se pudo conectar con Supabase: {e}")
            return pd.DataFrame(columns=cols)
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM apuestas ORDER BY id DESC", conn)
    conn.close()
    return df

init_db()

# ==========================================================
# CACHÉ PERSISTENTE EN SUPABASE + DISCO (AHORRO MÁXIMO DE API)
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
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)
    except Exception:
        pass
    return payload

def save_json_to_supabase_cache(cache_key, payload_dict):
    """Guarda JSON comprimido en la tabla nba_cache de Supabase (persiste entre reinicios y dispositivos)."""
    url, key = get_supabase_config()
    if not url:
        return False
    try:
        raw_json = json.dumps(payload_dict, ensure_ascii=False).encode("utf-8")
        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
            gz.write(raw_json)
        b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
        row = {
            "cache_key": cache_key,
            "updated_at": payload_dict.get("updated_at", datetime.now().strftime("%Y-%m-%d %H:%M")),
            "data_b64": b64_str,
        }
        resp = requests.post(
            f"{url}/rest/v1/nba_cache",
            headers=supabase_headers(key, prefer="resolution=merge-duplicates,return=minimal"),
            params={"on_conflict": "cache_key"},
            json=row,
            timeout=25,
        )
        return resp.status_code in (200, 201, 204)
    except Exception:
        return False

@st.cache_data(ttl=300)
def load_json_from_supabase_cache(cache_key):
    url, key = get_supabase_config()
    if not url:
        return None
    try:
        resp = requests.get(
            f"{url}/rest/v1/nba_cache",
            headers=supabase_headers(key),
            params={"select": "updated_at,data_b64", "cache_key": f"eq.{cache_key}"},
            timeout=20,
        )
        if resp.status_code == 200 and resp.json():
            row = resp.json()[0]
            raw_bytes = gzip.decompress(base64.b64decode(row["data_b64"]))
            return json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        pass
    return None

def load_persistent_cache(filepath, supa_key):
    """Lee primero de Supabase (sincronizado entre PC y teléfono) y usa disco local como respaldo."""
    cloud = load_json_from_supabase_cache(supa_key)
    if cloud:
        return cloud, "☁️ Supabase"
    local = load_disk_cache(filepath)
    if local:
        return local, "💾 Local"
    return None, None

def registrar_consumo_sgo(num_eventos):
    """Lleva un conteo mensual aproximado de objetos descargados de SportsGameOdds."""
    mes_actual = datetime.now().strftime("%Y-%m")
    stats, _ = load_persistent_cache("cache_sgo_usage.json", "sgo_usage_stats")
    if not stats or stats.get("month") != mes_actual:
        stats = {"month": mes_actual, "objects_used": 0, "calls": 0}
    stats["objects_used"] = int(stats.get("objects_used", 0)) + int(num_eventos)
    stats["calls"] = int(stats.get("calls", 0)) + 1
    stats["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    try:
        with open("cache_sgo_usage.json", "w", encoding="utf-8") as f:
            json.dump(stats, f)
    except Exception:
        pass
    save_json_to_supabase_cache("sgo_usage_stats", stats)
    load_json_from_supabase_cache.clear()
    return stats

# ==========================================================
# REPORTE DE LESIONES NBA EN VIVO (ESPN JSON GRATIS)
# ==========================================================
@st.cache_data(ttl=900)
def get_nba_injuries():
    try:
        resp = requests.get(ESPN_INJURIES_URL, timeout=15)
        if resp.status_code != 200:
            return pd.DataFrame(), {}, {}
        data = resp.json()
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
                detail = inj.get("details", {}).get("type", "") or short_comment

                entry = {
                    "Equipo": team_name,
                    "Jugador": p_name,
                    "Estado": status,
                    "Detalle": detail[:110]
                }
                rows.append(entry)
                player_map[normalize_name(p_name)] = entry
                team_map[team_nick].append(entry)

        return pd.DataFrame(rows), player_map, team_map
    except Exception:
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
# CONECTOR 1: SPORTSGAMEODDS v2 (MODO AHORRO: SOLO HOY + SUPABASE)
# ==========================================================
def fetch_sgo_events(api_key, solo_hoy=True):
    ahora = datetime.now(timezone.utc)
    desde = ahora - timedelta(hours=4)
    # 18h captura toda la jornada de hoy sin duplicar con los partidos de mañana (ahorra ~50% cuota)
    hasta = ahora + timedelta(hours=18 if solo_hoy else 38)

    params = {
        "leagueID": "NBA",
        "oddsAvailable": "true",
        "startsAfter": desde.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "startsBefore": hasta.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": 14 if solo_hoy else 20
    }
    try:
        resp = requests.get(SGO_EVENTS_URL, params=params, headers={"X-Api-Key": api_key}, timeout=25)
    except Exception as e:
        return [], "N/A", str(e), None

    remaining = resp.headers.get("x-ratelimit-remaining", resp.headers.get("x-requests-remaining", "OK"))
    if resp.status_code != 200:
        return [], remaining, f"HTTP {resp.status_code}: {resp.text[:250]}", None

    payload = resp.json()
    events = payload.get("data", []) if isinstance(payload, dict) else []
    saved = save_disk_cache(CACHE_SGO_EVENTS_FILE, events, remaining, markets=["all"])
    save_json_to_supabase_cache("sgo_events_cache", saved)
    registrar_consumo_sgo(len(events))
    load_json_from_supabase_cache.clear()
    return events, remaining, None, saved["updated_at"]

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
    spreads_home, totals_o, totals_u = [], [], []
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
        med_sp = float(np.median([x[0] for x in spreads_home]))
        best_sp = max(spreads_home, key=lambda x: x[1])
        res["spread_home"] = med_sp
        res["spread_home_odds"] = best_sp[1]
        res["spread_home_book"] = best_sp[2]
    if totals_o:
        med_ou = float(np.median([x[0] for x in totals_o]))
        best_to = max(totals_o, key=lambda x: x[1])
        res["total_line"] = med_ou
        res["total_over_odds"] = best_to[1]
        res["total_over_book"] = best_to[2]
    if totals_u:
        best_tu = max(totals_u, key=lambda x: x[1])
        res["total_under_odds"] = best_tu[1]
        res["total_under_book"] = best_tu[2]
    res["books_count"] = len(books_seen)
    return res

def parse_sgo_player_props(ev):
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
# CONECTOR 2: THE ODDS API v4 (RESPALDO CON CACHÉ SUPABASE)
# ==========================================================
def fetch_odds_games(api_key):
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
    saved = save_disk_cache(CACHE_ODDS_GAMES_FILE, data, remaining, markets=["h2h", "spreads", "totals"])
    save_json_to_supabase_cache("odds_games_cache", saved)
    load_json_from_supabase_cache.clear()
    return data, remaining, None, saved["updated_at"]

def fetch_event_player_props(api_key, event_id, markets_list, force_refresh=False):
    cache_file = f"cache_props_{event_id}.json"
    supa_key = f"odds_props_{event_id}"
    cached, _ = load_persistent_cache(cache_file, supa_key)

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
    saved = save_disk_cache(cache_file, data, remaining, markets=markets_to_fetch)
    save_json_to_supabase_cache(supa_key, saved)
    load_json_from_supabase_cache.clear()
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
    spreads_home, totals_o, totals_u = [], [], []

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
            elif m["key"] == "totals":
                for o in m.get("outcomes", []):
                    if o["name"] == "Over" and "point" in o:
                        totals_o.append((float(o["point"]), float(o["price"]), title))
                    elif o["name"] == "Under" and "point" in o:
                        totals_u.append((float(o["point"]), float(o["price"]), title))

    if spreads_home:
        best_sp = max(spreads_home, key=lambda x: x[1])
        res["spread_home"] = float(np.median([x[0] for x in spreads_home]))
        res["spread_home_odds"] = best_sp[1]
        res["spread_home_book"] = best_sp[2]
    if totals_o:
        best_to = max(totals_o, key=lambda x: x[1])
        res["total_line"] = float(np.median([x[0] for x in totals_o]))
        res["total_over_odds"] = best_to[1]
        res["total_over_book"] = best_to[2]
    if totals_u:
        best_tu = max(totals_u, key=lambda x: x[1])
        res["total_under_odds"] = best_tu[1]
        res["total_under_book"] = best_tu[2]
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
# FUNCIONES DE DATOS NBA (SUPABASE CACHE PRIMERO -> NBA_API RESPALDO)
# ==========================================================
def load_df_from_supabase_cache(cache_key):
    url, key = get_supabase_config()
    if not url:
        return pd.DataFrame(), None
    try:
        resp = requests.get(
            f"{url}/rest/v1/nba_cache",
            headers=supabase_headers(key),
            params={"select": "updated_at,data_b64", "cache_key": f"eq.{cache_key}"},
            timeout=20,
        )
        if resp.status_code == 200 and resp.json():
            row = resp.json()[0]
            raw_bytes = gzip.decompress(base64.b64decode(row["data_b64"]))
            df = pd.read_csv(io.BytesIO(raw_bytes), dtype={"GAME_ID": str})
            return df, row.get("updated_at")
    except Exception:
        pass
    return pd.DataFrame(), None

@st.cache_data(ttl=1800)
def get_nba_cache_updated_at(season):
    url, key = get_supabase_config()
    if not url:
        return None
    try:
        resp = requests.get(
            f"{url}/rest/v1/nba_cache",
            headers=supabase_headers(key),
            params={"select": "updated_at", "cache_key": f"eq.gamelogs_{season}"},
            timeout=10,
        )
        if resp.status_code == 200 and resp.json():
            return resp.json()[0].get("updated_at")
    except Exception:
        pass
    return None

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

@st.cache_data(ttl=1800)
def get_league_team_metrics(season):
    df_supa, _ = load_df_from_supabase_cache(f"teams_{season}")
    if not df_supa.empty:
        return df_supa
    try:
        adv = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Advanced", per_mode_detailed="PerGame", timeout=12
        ).get_data_frames()[0][["TEAM_ID", "TEAM_NAME", "GP", "W", "L", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE"]]

        opp = leaguedashteamstats.LeagueDashTeamStats(
            season=season, measure_type_detailed_defense="Opponent", per_mode_detailed="PerGame", timeout=12
        ).get_data_frames()[0][["TEAM_ID", "OPP_PTS", "OPP_REB", "OPP_AST", "OPP_FG3M"]]

        df = adv.merge(opp, on="TEAM_ID")
        df["OPP_PRA"] = df["OPP_PTS"] + df["OPP_REB"] + df["OPP_AST"]
        df["OPP_PR"] = df["OPP_PTS"] + df["OPP_REB"]
        df["OPP_PA"] = df["OPP_PTS"] + df["OPP_AST"]
        df["OPP_RA"] = df["OPP_REB"] + df["OPP_AST"]
        return df
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=1800)
def get_all_season_player_gamelogs(season):
    df, _ = load_df_from_supabase_cache(f"gamelogs_{season}")
    if df.empty:
        try:
            lg = leaguegamelog.LeagueGameLog(
                season=season,
                player_or_team_abbreviation="P",
                timeout=12
            )
            df = lg.get_data_frames()[0]
        except Exception:
            return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    if "PLAYER_ID" in df.columns:
        df["PLAYER_ID"] = pd.to_numeric(df["PLAYER_ID"], errors="coerce")
    for stat_c in ["PTS", "REB", "AST", "FG3M"]:
        if stat_c in df.columns:
            df[stat_c] = pd.to_numeric(df[stat_c], errors="coerce").fillna(0.0)

    df["MIN_NUM"] = df["MIN"].apply(parse_minutes)
    df["GAME_DATE_DT"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    df["PRA"] = df["PTS"] + df["REB"] + df["AST"]
    df["PR"] = df["PTS"] + df["REB"]
    df["PA"] = df["PTS"] + df["AST"]
    df["RA"] = df["REB"] + df["AST"]
    df["LOC"] = df["MATCHUP"].apply(lambda x: "Local" if "vs." in str(x) else "Visitante")
    df["OPP_ABBR"] = df["MATCHUP"].apply(lambda x: str(x).split()[-1])
    return df.sort_values(by="GAME_DATE_DT", ascending=False).reset_index(drop=True)

@st.cache_data(ttl=1800)
def get_player_gamelog(player_id, season):
    df_bulk = get_all_season_player_gamelogs(season)
    if not df_bulk.empty and "PLAYER_ID" in df_bulk.columns:
        sub = df_bulk[df_bulk["PLAYER_ID"] == player_id].copy()
        if not sub.empty:
            return sub.reset_index(drop=True)
    return pd.DataFrame()

@st.cache_data(ttl=300)
def get_today_games():
    try:
        board = scoreboard.ScoreBoard()
        return board.games.get_dict()
    except Exception:
        return []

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

def calcular_ev_kelly(prob_real, cuota, bankroll, kelly_frac=0.25):
    if not cuota or cuota <= 1.01 or prob_real <= 0.0:
        return 0.0, -999.0, 0.0
    prob_imp = 1.0 / cuota
    ev = (prob_real * (cuota - 1.0)) - (1.0 - prob_real)
    b = cuota - 1.0
    kelly_full = ((b * prob_real) - (1.0 - prob_real)) / b
    stake = max(0.0, kelly_full * kelly_frac * bankroll)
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

def evaluar_prop_pro(
    df_p, stat_col, linea, cuota_over, cuota_under, bankroll, kelly_frac,
    df_teams, abbr_to_full, home_team=None, away_team=None,
    condicion_manual=None, rival_manual=None, b2b_override=None, usage_boost=1.0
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

    proj_final = base_proj * loc_factor * opp_factor * pace_factor * b2b_factor * usage_boost

    prob_over_dist, dist_name = calcular_prob_over_modelo(linea, proj_final, std_dev, stat_col)
    hit_l10 = float((df_p.head(10)[stat_col] > linea).mean())
    prob_over = (0.75 * prob_over_dist) + (0.25 * hit_l10)
    prob_under = 1.0 - prob_over

    _, ev_o, stake_o = calcular_ev_kelly(prob_over, cuota_over, bankroll, kelly_frac)
    _, ev_u, stake_u = calcular_ev_kelly(prob_under, cuota_under, bankroll, kelly_frac)

    min_l5 = float(df_p.head(5)["MIN_NUM"].mean())
    std_min = float(df_p.head(10)["MIN_NUM"].std()) if len(df_p) >= 2 else 3.0
    if pd.isna(std_min):
        std_min = 3.0

    if cuota_over > 1.01 and (cuota_under <= 1.01 or ev_o >= ev_u):
        lado = "OVER"
    elif cuota_under > 1.01:
        lado = "UNDER"
    else:
        lado = "NONE"

    return {
        "lado": lado,
        "proj": proj_final,
        "base_proj": base_proj,
        "std_dev": std_dev,
        "dist_name": dist_name,
        "prob_over": prob_over,
        "prob_under": prob_under,
        "hit_l10_over": hit_l10,
        "hit_l10_pick": hit_l10 if lado == "OVER" else (1.0 - hit_l10),
        "ev_over": ev_o,
        "ev_under": ev_u,
        "ev_pick": ev_o if lado == "OVER" else (ev_u if lado == "UNDER" else -999.0),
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
        "factors": {
            "Localía": loc_factor,
            "Rival": opp_factor,
            "Pace": pace_factor,
            "B2B": b2b_factor,
            "Usage": usage_boost
        }
    }

def simular_partido_montecarlo_pro(h_row, a_row, n_sims=10000, rho=0.25):
    exp_pace = (h_row["PACE"] + a_row["PACE"]) / 2.0
    h_rtg = ((h_row["OFF_RATING"] + a_row["DEF_RATING"]) / 2.0) + 1.6
    a_rtg = ((a_row["OFF_RATING"] + h_row["DEF_RATING"]) / 2.0) - 1.6

    mean_h = (h_rtg * exp_pace) / 100.0
    mean_a = (a_rtg * exp_pace) / 100.0

    std_team = 11.2
    cov = [[std_team**2, rho * std_team**2], [rho * std_team**2, std_team**2]]
    rng = np.random.default_rng(42)
    sims = rng.multivariate_normal([mean_h, mean_a], cov, size=n_sims)
    return sims[:, 0], sims[:, 1], mean_h, mean_a, exp_pace

def evaluar_partido_para_top(game_obj, df_teams, bankroll, kelly_frac):
    hm = match_team_in_df(game_obj["home"], df_teams)
    am = match_team_in_df(game_obj["away"], df_teams)
    if not hm or not am:
        return []

    h_row = df_teams[df_teams["TEAM_NAME"] == hm].iloc[0]
    a_row = df_teams[df_teams["TEAM_NAME"] == am].iloc[0]
    sim_h, sim_a, mean_h, mean_a, _ = simular_partido_montecarlo_pro(h_row, a_row, n_sims=6000)

    margin = sim_h - sim_a
    totals = sim_h + sim_a
    p_home = float(np.mean(margin > 0))
    p_away = 1.0 - p_home

    partido_lbl = f"{game_obj['away'].split()[-1]} @ {game_obj['home'].split()[-1]}"
    candidatos = [
        ("ML", f"{game_obj['home']} ML", p_home, game_obj["ml_home"], game_obj["ml_home_book"], f"Proy {mean_h:.1f}-{mean_a:.1f}"),
        ("ML", f"{game_obj['away']} ML", p_away, game_obj["ml_away"], game_obj["ml_away_book"], f"Proy {mean_a:.1f}-{mean_h:.1f}"),
    ]
    if game_obj["total_line"] > 100:
        p_over = float(np.mean(totals > game_obj["total_line"]))
        p_under = 1.0 - p_over
        candidatos.append(("O/U", f"OVER {game_obj['total_line']} Pts", p_over, game_obj["total_over_odds"], game_obj["total_over_book"], f"Total {mean_h+mean_a:.1f}"))
        candidatos.append(("O/U", f"UNDER {game_obj['total_line']} Pts", p_under, game_obj["total_under_odds"], game_obj["total_under_book"], f"Total {mean_h+mean_a:.1f}"))

    if game_obj["spread_home"] != 0.0 and game_obj["spread_home_odds"] > 1.05:
        p_cov = float(np.mean((margin + game_obj["spread_home"]) > 0))
        candidatos.append((
            "SPREAD",
            f"{game_obj['home']} {game_obj['spread_home']:+.1f}",
            p_cov,
            game_obj["spread_home_odds"],
            game_obj["spread_home_book"],
            f"Margen {mean_h-mean_a:+.1f}"
        ))

    picks = []
    for mkt, sel, prob, cuota, book, proy_txt in candidatos:
        if not cuota or cuota <= 1.05 or book == "N/A":
            continue
        _, ev_v, stake_v = calcular_ev_kelly(prob, cuota, bankroll, kelly_frac)
        if ev_v <= 0:
            continue
        score = calcular_score_quant(ev_v, prob * 100.0, prob * 100.0, 3.0, "✅ Sano")
        grado = asignar_grado(ev_v, prob * 100.0, 3.0, "✅ Sano")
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
            "Prob. %": round(prob * 100.0, 1),
            "Hit L10 %": round(prob * 100.0, 0),
            "Min L5": 48.0,
            "Salud": "✅ Equipo",
            "Bajas Eq.": "-",
            "EV %": round(ev_v, 2),
            "Stake Kelly": round(stake_v, 2),
            "Matchup": "Simulación 6K"
        })
    return picks

def color_ev_cell(val):
    if val >= 6.0:
        return "background-color: #1b5e20; color: white; font-weight: bold"
    elif val > 0:
        return "background-color: #2e7d32; color: white"
    return "background-color: #7f0000; color: white"

# ==========================================================
# SIDEBAR GLOBAL (CON CONTROL DE AHORRO DE CUOTA)
# ==========================================================
st.sidebar.title("⚙️ Configuración Quant v3.5")
has_supa = bool(get_supabase_config()[0])
st.sidebar.caption("☁️ DB + Caché: Supabase conectado" if has_supa else "💾 Modo Local (SQLite)")

season_sel = st.sidebar.selectbox("📅 Temporada NBA", ["2026-27", "2025-26", "2024-25"], index=0)

if has_supa:
    nba_sync_ts = get_nba_cache_updated_at(season_sel)
    if nba_sync_ts:
        st.sidebar.caption(f"📊 Stats NBA: **{nba_sync_ts}**")
    else:
        st.sidebar.warning(f"Sin stats `{season_sel}` en Supabase. Corre `python sync_nba.py` en tu PC.")
    if st.sidebar.button("🔄 Recargar Stats NBA (0 cuota)", width="stretch"):
        get_nba_cache_updated_at.clear()
        get_league_team_metrics.clear()
        get_all_season_player_gamelogs.clear()
        get_player_gamelog.clear()
        load_json_from_supabase_cache.clear()
        st.rerun()

proveedor_api = st.sidebar.radio(
    "📡 Proveedor de Cuotas",
    ["SportsGameOdds", "The Odds API"],
    index=0,
    help="SportsGameOdds trae cartelera + todos los props en 1 sola descarga."
)
api_key = st.sidebar.text_input(
    f"🔑 API Key ({proveedor_api})",
    value=DEFAULT_API_KEY,
    type="password",
    help="Precargada desde Secrets. Solo se usa al presionar Actualizar."
)

bankroll = st.sidebar.number_input("💰 Bankroll Actual (Bs / USD)", min_value=10.0, value=200.0, step=10.0)
unidad_pct = st.sidebar.slider("Valor de 1 Unidad (% del Bankroll)", 0.5, 5.0, 2.0, 0.5)
unidad_val = bankroll * (unidad_pct / 100.0)
kelly_frac = st.sidebar.slider("Fracción de Kelly (0.25 = Conservador)", 0.10, 1.00, 0.25, 0.05)
st.sidebar.caption(f"1 Unidad (1U) = **{unidad_val:.2f}**")

st.sidebar.markdown("---")
st.sidebar.subheader(f"🛡️ Ahorro de Cuota ({proveedor_api})")
odds_games_parsed = []

if proveedor_api == "SportsGameOdds":
    cached_sgo, cache_src = load_persistent_cache(CACHE_SGO_EVENTS_FILE, "sgo_events_cache")
    usage_stats, _ = load_persistent_cache("cache_sgo_usage.json", "sgo_usage_stats")
    mes_hoy = datetime.now().strftime("%Y-%m")
    usados_mes = usage_stats.get("objects_used", 0) if (usage_stats and usage_stats.get("month") == mes_hoy) else 0
    st.sidebar.progress(min(1.0, usados_mes / SGO_MONTHLY_LIMIT), text=f"Uso mes ({mes_hoy}): {usados_mes} / {SGO_MONTHLY_LIMIT} obj.")

    solo_hoy_chk = st.sidebar.checkbox("Solo jornada de hoy (ahorra ~50% cuota)", value=True)
    mins_ago = minutos_desde_actualizacion(cached_sgo.get("updated_at") if cached_sgo else None)
    en_cooldown = mins_ago < REFRESH_COOLDOWN_MIN
    forzar_sgo = st.sidebar.checkbox(f"Forzar aunque actualicé hace {mins_ago}m", value=False) if en_cooldown else True

    if st.sidebar.button("🔄 Actualizar Cartelera + Props (SGO)", width="stretch"):
        if not api_key:
            st.sidebar.error("Pega tu API Key arriba primero.")
        elif en_cooldown and not forzar_sgo:
            st.sidebar.warning(f"Ya actualizaste hace {mins_ago} min (espera {REFRESH_COOLDOWN_MIN - mins_ago} min o marca 'Forzar').")
        else:
            raw_ev, rem_sgo, err_sgo, upd_at = fetch_sgo_events(api_key, solo_hoy=solo_hoy_chk)
            if err_sgo:
                st.sidebar.error(f"Error SGO: {err_sgo}")
            else:
                st.sidebar.success(f"Guardado en nube ({upd_at}) | {len(raw_ev)} partidos")
                st.rerun()

    if cached_sgo:
        odds_games_parsed = [parse_sgo_game_odds(ev) for ev in cached_sgo["data"]]
        st.sidebar.caption(f"{cache_src} ({cached_sgo['updated_at']}) | {len(odds_games_parsed)} partidos · **0 cuota al leer**")
    else:
        st.sidebar.info("Sin caché en nube. Pulsa Actualizar una vez al día.")
else:
    cached_games, cache_src = load_persistent_cache(CACHE_ODDS_GAMES_FILE, "odds_games_cache")
    if st.sidebar.button("🔄 Actualizar Cartelera (3 créditos)", width="stretch"):
        if not api_key:
            st.sidebar.error("Pega tu API Key arriba primero.")
        else:
            raw_odds, rem_credits, err_msg, upd_at = fetch_odds_games(api_key)
            if err_msg:
                st.sidebar.error(f"Error The Odds API: {err_msg}")
            else:
                st.sidebar.success(f"Actualizado ({upd_at}) | Restantes: **{rem_credits}**")
                st.rerun()

    if cached_games:
        odds_games_parsed = [parse_odds_game_odds(g) for g in cached_games["data"]]
        st.sidebar.caption(f"{cache_src} ({cached_games['updated_at']}) | Créditos: **{cached_games['remaining']}**")
    else:
        st.sidebar.info("Pulsa 'Actualizar Cartelera' una vez al día.")

# ==========================================================
# CARGA BASE
# ==========================================================
st.title("🏀 NBA Quant Analyzer v3.5 Pro")
st.caption(f"Temporada {season_sel} | Fuente: {proveedor_api} · Caché Persistente en Supabase · Modo Ahorro · Solo Líneas Reales")

df_teams = get_league_team_metrics(season_sel)
all_players, norm_players_map = get_all_players()
abbr_to_full, full_to_abbr = get_team_maps()
df_injuries, player_inj_map, team_inj_map = get_nba_injuries()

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
    st.caption("Usa las cuotas cacheadas en Supabase (0 consumo de API al buscar) y descarta líneas de un solo lado.")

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
        min_ev_top = tf1.number_input("EV mínimo (%)", value=2.0, step=0.5, key="top_min_ev")
        cuota_min_top = tf2.number_input("Cuota mín.", value=1.45, min_value=1.05, max_value=5.0, step=0.05, key="top_c_min")
        cuota_max_top = tf3.number_input("Cuota máx.", value=2.80, min_value=1.20, max_value=15.0, step=0.10, key="top_c_max")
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

        st.caption(f"📋 Partidos cargados hoy: **{len(odds_games_parsed)}** | Fuente: **{proveedor_api}** | Consumo al buscar: **0 cuota**")

        if st.button(f"⚡ Buscar Top {top_n} Mejores Apuestas de Hoy", type="primary", width="stretch"):
            all_candidates = []
            juegos_con_props = 0
            juegos_sin_cache = 0

            with st.spinner("Cargando estadísticas de jugadores NBA..."):
                df_all_logs = get_all_season_player_gamelogs(season_sel)

            if df_all_logs.empty and modo_picks != "Solo Partidos (Monte Carlo)":
                st.error("⚠️ No se encontraron estadísticas de jugadores. Ejecuta `python sync_nba.py` en tu PC y luego pulsa **🔄 Recargar Stats NBA (0 cuota)** en la barra lateral.")
            else:
                logs_by_pid = {}
                if not df_all_logs.empty and "PLAYER_ID" in df_all_logs.columns:
                    logs_by_pid = {pid: grp.reset_index(drop=True) for pid, grp in df_all_logs.groupby("PLAYER_ID")}

                prog_top = st.progress(0, text="Analizando todos los partidos de la jornada...")
                total_games = len(odds_games_parsed)

                for g_idx, g_obj in enumerate(odds_games_parsed):
                    partido_short = f"{g_obj['away'].split()[-1]} @ {g_obj['home'].split()[-1]}"
                    prog_top.progress((g_idx + 1) / max(1, total_games), text=f"Evaluando {partido_short} ({g_idx+1}/{total_games})...")

                    if modo_picks in ("Player Props + Partidos", "Solo Partidos (Monte Carlo)") and not df_teams.empty:
                        all_candidates.extend(evaluar_partido_para_top(g_obj, df_teams, bankroll, kelly_frac))

                    if modo_picks in ("Player Props + Partidos", "Solo Player Props") and top_markets:
                        props_g = []
                        if g_obj.get("provider") == "SportsGameOdds":
                            props_g = parse_sgo_player_props(g_obj["_raw_sgo"])
                        else:
                            c_ev, _ = load_persistent_cache(f"cache_props_{g_obj['id']}.json", f"odds_props_{g_obj['id']}")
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
                                home_team=g_obj["home"], away_team=g_obj["away"]
                            )
                            if res["lado"] == "NONE" or res["ev_pick"] <= 0:
                                continue

                            best_book = prop["over_book"] if res["lado"] == "OVER" else prop["under_book"]
                            if best_book == "N/A" or res["cuota_pick"] <= 1.01:
                                continue

                            prob_pick = (res["prob_over"] if res["lado"] == "OVER" else res["prob_under"]) * 100.0
                            hit_l10_pick = res["hit_l10_pick"] * 100.0
                            comp_out = get_teammates_out(res["player_team"], matched_name, team_inj_map)
                            grado = asignar_grado(res["ev_pick"], hit_l10_pick, res["std_min"], salud_badge)
                            score_q = calcular_score_quant(res["ev_pick"], hit_l10_pick, prob_pick, res["std_min"], salud_badge)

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
                                "Prob. %": round(prob_pick, 1),
                                "Hit L10 %": round(hit_l10_pick, 0),
                                "Min L5": round(res["min_l5"], 1),
                                "Salud": salud_badge,
                                "Bajas Eq.": f"{len(comp_out)} Out" if comp_out else "0",
                                "EV %": round(res["ev_pick"], 2),
                                "Stake Kelly": round(res["stake_pick"], 2),
                                "Matchup": res["matchup_txt"]
                            })

                prog_top.empty()

                if not all_candidates:
                    st.warning("No se encontraron picks positivos con cuotas reales. Verifica si las casas ya publicaron líneas para hoy.")
                else:
                    st.session_state["top_day_raw"] = pd.DataFrame(all_candidates)
                    info_extra = f" | Props reales en {juegos_con_props}/{total_games} partidos."
                    if juegos_sin_cache > 0:
                        info_extra += f" ({juegos_sin_cache} partidos sin caché de props en The Odds API)."
                    st.success(f"Análisis global completado: **{len(all_candidates)}** líneas reales con EV+ evaluadas{info_extra}")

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

            sort_col = "Score" if "Score" in orden_por else "EV %"
            df_filt = df_filt.sort_values(by=[sort_col, "EV %"], ascending=False)

            if uno_por_entidad:
                df_filt = df_filt.drop_duplicates(subset=["Entidad"], keep="first")

            df_top_show = df_filt.head(top_n).reset_index(drop=True)

            if df_top_show.empty:
                st.info("Ningún pick real supera los filtros actuales. Prueba bajar un poco el EV mínimo, Hit L10 o desmarcar 2-Way.")
            else:
                st.markdown(f"### 🥇 Top {len(df_top_show)} Mejores Apuestas de Hoy")

                n_cards = min(5, len(df_top_show))
                for idx in range(n_cards):
                    r = df_top_show.iloc[idx]
                    with st.container(border=True):
                        k1, k2, k3, k4, k5 = st.columns([2.6, 1.3, 1.3, 1.4, 1.0])
                        titulo_pick = f"**#{idx+1} {r['Grado']} — {r['Entidad']}**" if r["Tipo"] == "Player Prop" else f"**#{idx+1} {r['Grado']} — {r['Partido']}**"
                        tag_2w = "2-Way" if r["2-Way"] else "1-Lado"
                        k1.markdown(f"{titulo_pick}  \n🎯 `{r['Pick']}` · *{r['Partido']}* · {r['Matchup']} · *{tag_2w} ({r['Casas']} casas)*")
                        k2.metric("Cuota / Casa", f"{r['Cuota']:.2f}", f"{r['Mejor Casa']}")
                        k3.metric("Proy. / Prob.", f"{r['Proyección']}", f"Prob {r['Prob. %']:.1f}% | L10 {int(r['Hit L10 %'])}%")
                        k4.metric("EV% / Score", f"{r['EV %']:+.1f}%", f"Score {r['Score']}/100 | Kelly {r['Stake Kelly']:.1f}")
                        if k5.button("➕ Guardar", key=f"save_top_card_{idx}", width="stretch"):
                            sel_txt = f"{r['Entidad']} - {r['Pick']} ({r['Mejor Casa']})" if r["Tipo"] == "Player Prop" else f"{r['Pick']} ({r['Mejor Casa']})"
                            st_val = max(round(unidad_val, 1), float(r["Stake Kelly"]))
                            guardar_apuesta(f"Top del Día ({r['Tipo']})", sel_txt, float(r["Cuota"]), st_val)
                            st.toast(f"Guardado en Bankroll: {sel_txt}")

                st.markdown(f"##### 📋 Tabla Completa del Top {len(df_top_show)}")
                cols_show = [
                    "Score", "Grado", "Partido", "Entidad", "Pick", "Mejor Casa", "Casas",
                    "Cuota", "Proyección", "Prob. %", "Hit L10 %", "Min L5",
                    "Bajas Eq.", "EV %", "Stake Kelly", "Matchup"
                ]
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

        f1, f2, f3, f4 = st.columns(4)
        forzar_api = False if is_sgo else f1.checkbox("Forzar descarga nueva", value=False)
        if is_sgo:
            f1.caption("⚡ SGO: caché nube (0 cuota extra).")
        solo_2w_scan = f2.checkbox("Solo líneas 2-Way (O/U reales)", value=True, key="scan_2w")
        ocultar_out = f3.checkbox("Ocultar Out / Doubtful", value=True)
        solo_positivos = f4.checkbox("Solo grados A+, A y B", value=False)

        if is_sgo:
            btn_label = "🚀 Escanear Props del Partido (0 cuota extra)"
        else:
            cache_file = f"cache_props_{game_obj['id']}.json"
            cached_ev, _ = load_persistent_cache(cache_file, f"odds_props_{game_obj['id']}")
            req_api_markets = [REVERSE_MARKET_MAP[m] for m in stat_filter]
            cache_covers_all = bool(cached_ev and set(req_api_markets).issubset(set(cached_ev.get("markets", []))))
            btn_label = (
                "🚀 Escanear desde Caché (0 créditos)"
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

                if is_sgo:
                    props_raw = parse_sgo_player_props(game_obj["_raw_sgo"])
                    origen = "☁️ SportsGameOdds (Caché Supabase - 0 cuota extra)"
                else:
                    req_api_markets = [REVERSE_MARKET_MAP[m] for m in stat_filter]
                    cache_file = f"cache_props_{game_obj['id']}.json"
                    cached_ev, _ = load_persistent_cache(cache_file, f"odds_props_{game_obj['id']}")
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
                            origen = "☁️ Caché (0 créditos)" if from_cache else f"📡 The Odds API (Restantes: {rem_s})"

                if err_s:
                    st.error(f"Error al obtener props: {err_s}")
                else:
                    st.session_state["loaded_props"] = props_raw
                    st.session_state["loaded_game"] = game_obj

                    props_filtrados = [p for p in props_raw if p["stat"] in stat_filter]
                    if not props_filtrados:
                        st.warning("Aún no hay Player Props publicados para los mercados seleccionados en este partido.")
                    else:
                        with st.spinner("Evaluando jugadores con estadísticas NBA..."):
                            df_all_logs_check = get_all_season_player_gamelogs(season_sel)
                            if df_all_logs_check.empty:
                                st.error("⚠️ No se pudieron cargar las estadísticas de jugadores. Ejecuta `python sync_nba.py` en tu PC y pulsa **🔄 Recargar Stats NBA (0 cuota)**.")
                                gamelog_cache = {}
                            else:
                                unique_players = sorted(list({p["player"] for p in props_filtrados}))
                                gamelog_cache = {}
                                for p_name in unique_players:
                                    matched = match_nba_player(p_name, norm_players_map)
                                    if matched:
                                        df_g = get_player_gamelog(all_players[matched], season_sel)
                                        if not df_g.empty and len(df_g) >= 3:
                                            gamelog_cache[p_name] = (matched, df_g)

                        if gamelog_cache:
                            resultados = []
                            for prop in props_filtrados:
                                if prop["player"] not in gamelog_cache:
                                    continue
                                matched_name, df_p = gamelog_cache[prop["player"]]
                                res = evaluar_prop_pro(
                                    df_p, prop["stat"], prop["line"], prop["over"], prop["under"],
                                    bankroll, kelly_frac, df_teams, abbr_to_full,
                                    home_team=game_obj["home"], away_team=game_obj["away"]
                                )
                                if res["lado"] == "NONE":
                                    continue
                                best_book = prop["over_book"] if res["lado"] == "OVER" else prop["under_book"]
                                if best_book == "N/A" or res["cuota_pick"] <= 1.01:
                                    continue

                                salud_badge, _ = get_player_injury_badge(matched_name, player_inj_map)
                                comp_out = get_teammates_out(res["player_team"], matched_name, team_inj_map)
                                novig_p = prop["novig_over"] if res["lado"] == "OVER" else prop["novig_under"]
                                prob_pick = res["prob_over"] if res["lado"] == "OVER" else res["prob_under"]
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
                                    "Modelo %": round(prob_pick * 100, 1),
                                    "NoVig Mkt %": round(novig_p * 100, 1),
                                    "Hit L10 %": round(res["hit_l10_pick"] * 100, 0),
                                    "Min L5": round(res["min_l5"], 1),
                                    "B2B": "⚠️ Sí" if res["es_b2b"] else "No",
                                    "Matchup": res["matchup_txt"],
                                    "Mercado": prop["stat"],
                                    "Dist.": res["dist_name"],
                                    "EV %": round(res["ev_pick"], 2),
                                    "Stake Kelly": round(res["stake_pick"], 2)
                                })

                            df_scan = pd.DataFrame(resultados).sort_values(by="EV %", ascending=False).reset_index(drop=True) if resultados else pd.DataFrame()
                            st.session_state["scan_results"] = df_scan
                            st.success(f"Escaneo completo: {len(df_scan)} líneas reales | Origen: **{origen}**")

        if "scan_results" in st.session_state and not st.session_state["scan_results"].empty:
            df_res = st.session_state["scan_results"]
            df_view = df_res[(df_res["EV %"] >= min_ev_filter) & (df_res["Mercado"].isin(stat_filter))].copy()
            if solo_2w_scan:
                df_view = df_view[df_view["2-Way"] == True]
            if ocultar_out:
                df_view = df_view[~df_view["Salud"].str.contains("Out|Doubtful", case=False, na=False)]
            if solo_positivos:
                df_view = df_view[df_view["Grado"].str.contains("A\\+|✅ A|🟡 B", regex=True)]

            if df_view.empty:
                st.info("Ninguna línea cumple con los filtros actuales.")
            else:
                top3 = df_view.head(3)
                t_cols = st.columns(len(top3))
                for i, (_, row) in enumerate(top3.iterrows()):
                    t_cols[i].metric(
                        f"{row['Grado']} {row['Jugador']}",
                        f"{row['Pick']} @ {row['Cuota']}",
                        f"EV {row['EV %']:+.1f}% | {row['Mejor Casa']}"
                    )

                st.dataframe(
                    df_view.style.map(color_ev_cell, subset=["EV %"]),
                    width="stretch",
                    hide_index=True
                )

                with st.expander("➕ Enviar pick del Escáner a Mi Bankroll"):
                    pick_opts = [
                        f"{r['Grado']} {r['Jugador']} - {r['Pick']} @ {r['Cuota']} ({r['Mejor Casa']} | EV {r['EV %']:+.1f}%)"
                        for _, r in df_view.iterrows()
                    ]
                    g1, g2, g3 = st.columns([3, 1, 1])
                    idx_save = g1.selectbox("Elige el pick", range(len(pick_opts)), format_func=lambda i: pick_opts[i])
                    row_save = df_view.iloc[idx_save]
                    stake_save = g2.number_input("Stake", min_value=1.0, value=max(round(unidad_val, 1), float(row_save["Stake Kelly"])), step=5.0, key="scan_stake")
                    if g3.button("Guardar Pick", width="stretch"):
                        guardar_apuesta("Escáner +EV", f"{row_save['Jugador']} - {row_save['Pick']} ({row_save['Mejor Casa']})", float(row_save["Cuota"]), stake_save)
                        st.success("Guardado en Mi Bankroll.")

# ==========================================================
# TAB 3: PLAYER PROPS PRO (SPLITS, ALT-LINES, IMPACTO BAJAS)
# ==========================================================
with tab3:
    st.subheader("🎯 Análisis Profundo de Player Props (Splits, H2H, Alt-Lines y Bajas)")
    team_list = sorted(df_teams["TEAM_NAME"].tolist()) if not df_teams.empty else []

    player_keys = sorted(all_players.keys())
    default_player = player_keys[0] if player_keys else ""
    default_stat, default_line, default_over, default_under = "PTS", 20.5, 1.85, 1.85

    if "loaded_props" in st.session_state and st.session_state["loaded_props"]:
        with st.container(border=True):
            st.markdown("⚡ **Líneas reales descargadas del partido actual (priorizando 2-Way):**")
            props_list = [p for p in st.session_state["loaded_props"] if p.get("is_two_way")] or st.session_state["loaded_props"]
            prop_labels = [
                f"{p['player']} | {p['stat']} {p['line']} (O: {p['over']:.2f} {p['over_book']} / U: {p['under']:.2f} {p['under_book']})"
                for p in props_list
            ]
            chosen_idx = st.selectbox("Selecciona una línea en vivo", range(len(prop_labels)), format_func=lambda i: prop_labels[i])
            p_sel = props_list[chosen_idx]
            matched_name = match_nba_player(p_sel["player"], norm_players_map)
            if matched_name:
                default_player = matched_name
            default_stat = p_sel["stat"]
            default_line = p_sel["line"]
            default_over = p_sel["over"] if p_sel["over"] >= 1.05 else 1.85
            default_under = p_sel["under"] if p_sel["under"] >= 1.05 else 1.85
            if not p_sel.get("is_two_way"):
                st.caption("⚠️ Esta línea solo tiene un lado publicado por la API; ajusta manualmente la cuota de tu casa (ej. Stake.com) abajo.")

    stat_options = ["PTS", "REB", "AST", "FG3M", "PRA", "PR", "PA", "RA"]

    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    player_name = c1.selectbox("Jugador", player_keys, index=player_keys.index(default_player) if default_player in player_keys else 0)
    stat_col = c2.selectbox("Mercado", stat_options, index=stat_options.index(default_stat))
    linea = c3.number_input("Línea", min_value=0.5, value=float(default_line), step=0.5)
    condicion = c4.selectbox("Condición", ["Local", "Visitante"])

    c5, c6, c7, c8 = st.columns([2, 1, 1, 1])
    rival = c5.selectbox("Rival de Hoy", ["Sin ajuste"] + team_list, index=0)
    cuota_over = c6.number_input("Cuota OVER (tu casa)", min_value=1.05, value=max(1.05, float(default_over)), step=0.05)
    cuota_under = c7.number_input("Cuota UNDER (tu casa)", min_value=1.05, value=max(1.05, float(default_under)), step=0.05)
    usage_slider = c8.slider("Ajuste Usage %", -15, 20, 0, 1, help="Sube si falta una estrella del mismo equipo.")

    if player_name:
        salud_p, info_p = get_player_injury_badge(player_name, player_inj_map)
        if info_p:
            if "out" in info_p["Estado"].lower():
                st.error(f"🚨 **ALERTA DE LESIÓN:** {player_name} figura como **{info_p['Estado']}** ({info_p['Detalle']}).")
            else:
                st.warning(f"⚠️ **REPORTE DE LESIÓN:** {player_name} figura como **{info_p['Estado']}** ({info_p['Detalle']}).")

        with st.spinner(f"Cargando datos avanzados de {player_name}..."):
            df_p = get_player_gamelog(all_players[player_name], season_sel)

        if df_p.empty or len(df_p) < 3:
            if get_all_season_player_gamelogs(season_sel).empty:
                st.error("⚠️ No hay estadísticas sincronizadas en Supabase para esta temporada. Corre `python sync_nba.py` en tu PC y pulsa **🔄 Recargar Stats NBA (0 cuota)**.")
            else:
                st.warning("No hay suficientes partidos registrados esta temporada para este jugador.")
        else:
            p_abbr = str(df_p.iloc[0]["MATCHUP"]).split()[0]
            p_team_full = abbr_to_full.get(p_abbr, "")
            comp_out = get_teammates_out(p_team_full, player_name, team_inj_map)
            if comp_out:
                nombres_out = ", ".join([f"{x['Jugador']} ({x['Estado']})" for x in comp_out])
                st.info(f"🩺 **Bajas reportadas en {p_team_full}:** {nombres_out}")

            dias_desc, auto_b2b = detectar_descanso(df_p)
            es_b2b_manual = st.checkbox(
                f"Aplicar fatiga Back-to-Back (-4%) — Detectado automáticamente: {'Sí (0 días descanso)' if auto_b2b else f'No ({dias_desc} días descanso)'}",
                value=auto_b2b
            )

            res = evaluar_prop_pro(
                df_p, stat_col, linea, cuota_over, cuota_under, bankroll, kelly_frac,
                df_teams, abbr_to_full,
                condicion_manual=condicion,
                rival_manual=rival,
                b2b_override=es_b2b_manual,
                usage_boost=1.0 + (usage_slider / 100.0)
            )
            grado = asignar_grado(res["ev_pick"], res["hit_l10_pick"] * 100, res["std_min"], salud_p)

            if res["ev_pick"] >= 3.0:
                if res["lado"] == "OVER":
                    st.success(f"{grado} **SEÑAL OVER {linea} {stat_col}** | Proy: **{res['proj']:.1f}** ({res['dist_name']}) | EV: **{res['ev_over']:+.1f}%** | Stake Kelly: **{res['stake_over']:.2f}** ({res['stake_over']/unidad_val:.2f}U)")
                else:
                    st.info(f"{grado} **SEÑAL UNDER {linea} {stat_col}** | Proy: **{res['proj']:.1f}** ({res['dist_name']}) | EV: **{res['ev_under']:+.1f}%** | Stake Kelly: **{res['stake_under']:.2f}** ({res['stake_under']/unidad_val:.2f}U)")
            else:
                st.warning(f"{grado} **SIN VALOR CLARO** | Proy: **{res['proj']:.1f}** | EV Over: {res['ev_over']:+.1f}% | EV Under: {res['ev_under']:+.1f}%")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Proyección Ajustada", f"{res['proj']:.1f}", f"{res['proj'] - linea:+.1f} vs Línea")
            m2.metric("Prob. OVER", f"{res['prob_over']*100:.1f}%", f"EV: {res['ev_over']:+.1f}%")
            m3.metric("Prob. UNDER", f"{res['prob_under']*100:.1f}%", f"EV: {res['ev_under']:+.1f}%")
            m4.metric("Hit L5 / L10", f"{(df_p.head(5)[stat_col]>linea).mean()*100:.0f}% / {res['hit_l10_over']*100:.0f}%", f"Temp: {(df_p[stat_col]>linea).mean()*100:.0f}%")
            m5.metric("Minutos L5", f"{res['min_l5']:.1f}m", f"Desv: ±{res['std_min']:.1f}m")

            fac = res["factors"]
            st.caption(
                f"**Matchup:** {res['matchup_txt']} | **Modelo:** {res['dist_name']} | "
                f"**Factores:** Loc x{fac['Localía']:.2f} · Rival x{fac['Rival']:.2f} · Pace x{fac['Pace']:.2f} · B2B x{fac['B2B']:.2f} · Usage x{fac['Usage']:.2f}"
            )

            n_games_chart = st.slider("Partidos a mostrar en gráfico", 5, min(30, len(df_p)), min(15, len(df_p)))
            df_chart = df_p.head(n_games_chart).iloc[::-1].copy()
            colores = ["#00E676" if v > linea else "#FF1744" for v in df_chart[stat_col]]

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df_chart["GAME_DATE"].astype(str) + "<br>" + df_chart["MATCHUP"],
                y=df_chart[stat_col],
                marker_color=colores,
                text=df_chart[stat_col],
                textposition="outside",
                name=stat_col
            ))
            fig.add_trace(go.Scatter(
                x=df_chart["GAME_DATE"].astype(str) + "<br>" + df_chart["MATCHUP"],
                y=df_chart["MIN_NUM"],
                mode="lines+markers",
                name="Minutos",
                yaxis="y2",
                line=dict(color="#FFD600", width=2, dash="dot"),
                opacity=0.75
            ))
            fig.add_hline(y=linea, line_dash="dash", line_color="yellow", annotation_text=f"Línea: {linea}")
            fig.add_hline(y=res["proj"], line_dash="dot", line_color="#00B0FF", annotation_text=f"Proy: {res['proj']:.1f}")
            fig.update_layout(
                template="plotly_dark",
                height=420,
                margin=dict(t=35, b=20),
                yaxis=dict(title=stat_col),
                yaxis2=dict(title="Minutos", overlaying="y", side="right", showgrid=False, range=[0, 48]),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, width="stretch")

            sp_col, alt_col = st.columns(2)
            with sp_col:
                st.markdown("##### 📊 Splits de Temporada y H2H")
                splits_rows = [
                    ("Últimos 5", df_p.head(5)),
                    ("Últimos 10", df_p.head(10)),
                    ("Temporada Completa", df_p),
                    ("Local", df_p[df_p["LOC"] == "Local"]),
                    ("Visitante", df_p[df_p["LOC"] == "Visitante"]),
                    ("En Victorias (W)", df_p[df_p["WL"] == "W"]),
                    ("En Derrotas (L)", df_p[df_p["WL"] == "L"]),
                ]
                if rival != "Sin ajuste" and rival in full_to_abbr:
                    r_abbr = full_to_abbr[rival]
                    splits_rows.append((f"H2H vs {r_abbr}", df_p[df_p["OPP_ABBR"] == r_abbr]))

                sp_data = []
                for lbl, sub in splits_rows:
                    if len(sub) > 0:
                        sp_data.append({
                            "Split": lbl,
                            "PJ": len(sub),
                            f"Prom {stat_col}": round(sub[stat_col].mean(), 1),
                            "Prom MIN": round(sub["MIN_NUM"].mean(), 1),
                            f"Hit > {linea}": f"{(sub[stat_col] > linea).mean()*100:.0f}%"
                        })
                st.dataframe(pd.DataFrame(sp_data), width="stretch", hide_index=True)

            with alt_col:
                st.markdown("##### 🪜 Líneas Alternativas (Alt-Lines / Parlays)")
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
                        "Hit L10 O": f"{h10_al*100:.0f}%"
                    })
                st.dataframe(pd.DataFrame(alt_rows), width="stretch", hide_index=True)

            with st.expander("🩺 Analizar Impacto de Compañero Ausente (Rendimiento CON vs. SIN)"):
                st.caption("Cruza los partidos de esta temporada donde el compañero seleccionado NO jugó.")
                sugeridos = [match_nba_player(x["Jugador"], norm_players_map) for x in comp_out]
                sugeridos = [x for x in sugeridos if x and x != player_name]
                opciones_comp = sugeridos + [p for p in player_keys if p != player_name and p not in sugeridos]

                ic1, ic2 = st.columns([3, 1])
                comp_sel = ic1.selectbox("Compañero a evaluar (las bajas de hoy salen primero)", opciones_comp, key="comp_onoff")
                if ic2.button("Calcular Split", width="stretch"):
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

            with st.expander("➕ Registrar esta apuesta en Mi Bankroll"):
                b1, b2, b3 = st.columns([2, 1, 1])
                side_pick = b1.selectbox("Lado elegido", [f"OVER {linea} {stat_col}", f"UNDER {linea} {stat_col}"])
                cuota_pick = cuota_over if "OVER" in side_pick else cuota_under
                stake_default = res["stake_over"] if "OVER" in side_pick else res["stake_under"]
                stake_reg = b2.number_input("Stake a apostar", min_value=1.0, value=max(round(unidad_val, 1), round(stake_default, 1)), step=5.0)
                if b3.button("Guardar Apuesta", width="stretch"):
                    guardar_apuesta("Player Prop", f"{player_name} - {side_pick}", cuota_pick, stake_reg)
                    st.success("Apuesta guardada en tu historial.")

# ==========================================================
# TAB 4: MATCHUPS & DEFENSA DE EQUIPOS
# ==========================================================
with tab4:
    st.subheader("🛡️ Ranking Defensivo y Ritmo de Equipos (Detector de Spots)")
    st.caption("Identifica los equipos más rápidos (Pace alto) y las defensas más permisivas por estadística antes de buscar props.")
    if df_teams.empty:
        st.warning("No se pudieron cargar las métricas de equipos. Corre `python sync_nba.py` en tu PC y pulsa **🔄 Recargar Stats NBA (0 cuota)**.")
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
    st.subheader("🏥 Reporte Oficial de Lesiones NBA (En Vivo - ESPN)")
    if df_injuries.empty:
        st.warning("No se pudo conectar con el reporte de lesiones en este momento.")
    else:
        i1, i2, i3, i4 = st.columns([2, 2, 2, 1])
        eq_filtro = i1.multiselect("Equipo", sorted(df_injuries["Equipo"].unique().tolist()))
        est_filtro = i2.multiselect("Estado", sorted(df_injuries["Estado"].unique().tolist()))
        busq_jug = i3.text_input("Buscar jugador", placeholder="Ej: LeBron, Jokic...")
        if i4.button("🔄 Refrescar", width="stretch"):
            get_nba_injuries.clear()
            st.rerun()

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
        st.warning("No se pudieron cargar las estadísticas avanzadas de los equipos. Corre `python sync_nba.py` en tu PC y recarga Stats NBA.")
    else:
        t_names = sorted(df_teams["TEAM_NAME"].tolist())
        idx_h, idx_a, def_ou, def_ml_h, def_sp = 0, 1, 226.5, 1.85, -3.5

        if odds_games_parsed:
            mc_labels = ["Selección manual"] + [
                f"{g['away']} @ {g['home']} (Spread {g['spread_home']:+.1f} | O/U {g['total_line']} | ML Loc {g['ml_home']})"
                for g in odds_games_parsed
            ]
            mc_pick = st.selectbox("⚡ Cargar partido y cuotas reales de hoy:", mc_labels)
            if mc_pick != "Selección manual":
                g_mc = odds_games_parsed[mc_labels.index(mc_pick) - 1]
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
            h_row = df_teams[df_teams["TEAM_NAME"] == home_t].iloc[0]
            a_row = df_teams[df_teams["TEAM_NAME"] == away_t].iloc[0]
            sim_h, sim_a, mean_h, mean_a, exp_pace = simular_partido_montecarlo_pro(h_row, a_row)

            margin = sim_h - sim_a
            totals = sim_h + sim_a

            prob_home_win = float(np.mean(margin > 0))
            prob_cover_home = float(np.mean((margin + spread_home) > 0))
            prob_over = float(np.mean(totals > linea_ou))
            fair_odds_home = 1.0 / prob_home_win if prob_home_win > 0 else 99.0
            _, ev_ml, stake_ml = calcular_ev_kelly(prob_home_win, cuota_ml_home, bankroll, kelly_frac)

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric(f"{home_t.split()[-1]} (Loc)", f"{mean_h:.1f} pts", f"Win: {prob_home_win*100:.1f}%")
            k2.metric(f"{away_t.split()[-1]} (Vis)", f"{mean_a:.1f} pts", f"Win: {(1-prob_home_win)*100:.1f}%")
            k3.metric(f"Spread Loc ({spread_home:+.1f})", f"{prob_cover_home*100:.1f}%", f"Margen Proy: {mean_h-mean_a:+.1f}")
            k4.metric("Total Proyectado", f"{mean_h + mean_a:.1f} pts", f"Over {linea_ou}: {prob_over*100:.1f}%")
            k5.metric("Cuota Justa ML Loc", f"{fair_odds_home:.2f}", f"EV ML: {ev_ml:+.1f}%")

            g_left, g_right = st.columns(2)
            with g_left:
                fig_tot = go.Figure()
                fig_tot.add_trace(go.Histogram(x=totals, nbinsx=45, marker_color="#2979FF", opacity=0.85))
                fig_tot.add_vline(x=linea_ou, line_dash="dash", line_color="yellow", annotation_text=f"O/U {linea_ou}")
                fig_tot.update_layout(title="Distribución de Puntos Totales", template="plotly_dark", height=320, margin=dict(t=40, b=20))
                st.plotly_chart(fig_tot, width="stretch")

            with g_right:
                fig_sp = go.Figure()
                fig_sp.add_trace(go.Histogram(x=margin, nbinsx=45, marker_color="#00E676", opacity=0.85))
                fig_sp.add_vline(x=-spread_home, line_dash="dash", line_color="yellow", annotation_text=f"Corte Spread {-spread_home:+.1f}")
                fig_sp.update_layout(title="Distribución de Margen (Local - Visitante)", template="plotly_dark", height=320, margin=dict(t=40, b=20))
                st.plotly_chart(fig_sp, width="stretch")

            comp = pd.DataFrame({
                "Métrica Avanzada": ["Récord (W-L)", "Offensive Rating", "Defensive Rating", "Net Rating", "Pace (Ritmo)"],
                home_t: [f"{int(h_row['W'])}-{int(h_row['L'])}", f"{h_row['OFF_RATING']:.1f}", f"{h_row['DEF_RATING']:.1f}", f"{h_row['NET_RATING']:+.1f}", f"{h_row['PACE']:.1f}"],
                away_t: [f"{int(a_row['W'])}-{int(a_row['L'])}", f"{a_row['OFF_RATING']:.1f}", f"{a_row['DEF_RATING']:.1f}", f"{a_row['NET_RATING']:+.1f}", f"{a_row['PACE']:.1f}"]
            })
            st.dataframe(comp, width="stretch", hide_index=True)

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

        _, ev_parlay, stake_par = calcular_ev_kelly(prob_tot, cuota_tot, bankroll, kelly_frac)
        pm1, pm2 = st.columns(2)
        pm1.metric("Cuota Combinada", f"{cuota_tot:.2f}", f"Retorno: {monto_p * cuota_tot:.2f}")
        pm2.metric("Prob. Real / EV", f"{prob_tot*100:.1f}%", f"EV: {ev_parlay:+.1f}%")

        if st.button("Guardar Parlay en Bankroll", width="stretch"):
            nombre_p = " + ".join(desc_legs) if desc_legs else f"Parlay {num_legs} patas"
            guardar_apuesta("Parlay", nombre_p, round(cuota_tot, 2), monto_p)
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
# TAB 8: BANKROLL, ANALYTICS Y EXPORTACIÓN CSV
# ==========================================================
with tab8:
    st.subheader("📊 Control de Bankroll, Unidades y Analytics de ROI")
    df_bets = cargar_apuestas()

    if df_bets.empty:
        st.info("Aún no tienes apuestas registradas. Guarda una desde Top Picks, el Escáner, Player Props o Parlays.")
    else:
        for num_col in ["cuota", "stake", "ganancia_neta"]:
            df_bets[num_col] = pd.to_numeric(df_bets[num_col], errors="coerce").fillna(0.0)

        cerradas = df_bets[df_bets["estado"].isin(["Ganada", "Perdida"])]
        total_apostado = cerradas["stake"].sum()
        ganancia_neta = cerradas["ganancia_neta"].sum()
        roi = (ganancia_neta / total_apostado * 100) if total_apostado > 0 else 0.0
        win_rate = (len(cerradas[cerradas["estado"] == "Ganada"]) / len(cerradas) * 100) if len(cerradas) > 0 else 0.0
        unidades_netas = ganancia_neta / unidad_val if unidad_val > 0 else 0.0

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("Ganancia Neta", f"{ganancia_neta:+.2f}", f"{unidades_netas:+.2f} U")
        r2.metric("ROI Real", f"{roi:+.1f}%", f"Apostado: {total_apostado:.1f}")
        r3.metric("Win Rate", f"{win_rate:.1f}%", f"{len(cerradas)} cerradas")
        r4.metric("Cuota Prom.", f"{cerradas['cuota'].mean():.2f}" if not cerradas.empty else "0.00")
        r5.metric("Pendientes", f"{len(df_bets[df_bets['estado']=='Pendiente'])}")

        if not cerradas.empty:
            ch_l, ch_r = st.columns([2, 1])
            with ch_l:
                evol = cerradas.iloc[::-1].copy()
                evol["Acumulado"] = evol["ganancia_neta"].cumsum()
                fig_roi = go.Figure()
                fig_roi.add_trace(go.Scatter(
                    x=evol["fecha"], y=evol["Acumulado"],
                    mode="lines+markers", line=dict(color="#00E676", width=3),
                    fill="tozeroy", fillcolor="rgba(0, 230, 118, 0.1)"
                ))
                fig_roi.update_layout(title="Evolución de Ganancias Netas", template="plotly_dark", height=300, margin=dict(t=35, b=20))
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

        st.dataframe(df_bets, width="stretch", hide_index=True)

        st.markdown("**Actualizar resultado de una apuesta:**")
        u1, u2, u3, u4 = st.columns([1, 2, 1, 1])
        bet_ids = df_bets["id"].tolist()
        id_sel = u1.selectbox("ID", bet_ids)
        fila_sel = df_bets[df_bets["id"] == id_sel].iloc[0]
        nuevo_est = u2.selectbox("Nuevo Estado", ["Ganada", "Perdida", "Pendiente", "Nula"])
        if u3.button("Actualizar", width="stretch"):
            actualizar_estado_apuesta(id_sel, nuevo_est, fila_sel["cuota"], fila_sel["stake"])
            st.rerun()
        if u4.button("Eliminar", width="stretch"):
            eliminar_apuesta(id_sel)
            st.rerun()

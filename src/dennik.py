"""Načítanie najbližších neodohraných zápasov pre Top 5 líg a ukladanie tipov do Tipérskeho denníka."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import urllib.request
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from src.config import DATA_DIR, TEAM_ALIASES

TIPS_JOURNAL_JSON: Path = DATA_DIR / "tips_journal.json"
WALLET_JSON: Path = DATA_DIR / "wallet.json"
LEADERBOARD_JSON: Path = DATA_DIR / "leaderboard.json"
INITIAL_BALANCE: float = 100.0
_JOURNAL_LOCK = threading.Lock()
_LEADERBOARD_LOCK = threading.Lock()

ESPN_LEAGUE_CODES: dict[str, str] = {
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Serie A": "ita.1",
    "Bundesliga": "ger.1",
    "Ligue 1": "fra.1",
}

ESPN_TEAM_ALIASES: dict[str, str] = {
    **TEAM_ALIASES,
    # Premier League
    "Brighton & Hove Albion": "Brighton",
    "Coventry City": "Coventry",
    # La Liga
    "Alavés": "Alaves",
    "Athletic Club": "Ath Bilbao",
    "Atlético Madrid": "Ath Madrid",
    "Celta Vigo": "Celta",
    "Deportivo": "La Coruna",
    "Deportivo La Coruña": "La Coruna",
    "Espanyol": "Espanol",
    "Málaga": "Malaga",
    "Racing Santander": "Santander",
    "Rayo Vallecano": "Vallecano",
    "Real Betis": "Betis",
    "Real Sociedad": "Sociedad",
    # Serie A
    "AC Milan": "Milan",
    "AS Roma": "Roma",
    "Internazionale": "Inter",
    # Bundesliga
    "1. FC Union Berlin": "Union Berlin",
    "Bayer Leverkusen": "Leverkusen",
    "Borussia Dortmund": "Dortmund",
    "Borussia Mönchengladbach": "M'gladbach",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "FC Augsburg": "Augsburg",
    "FC Cologne": "FC Koln",
    "1. FC Köln": "FC Koln",
    "Hamburg SV": "Hamburg",
    "Hamburger SV": "Hamburg",
    "SC Freiburg": "Freiburg",
    "SC Paderborn 07": "Paderborn",
    "SV Elversberg": "Elversberg",
    "TSG Hoffenheim": "Hoffenheim",
    "VfB Stuttgart": "Stuttgart",
    # Ligue 1
    "AJ Auxerre": "Auxerre",
    "AS Monaco": "Monaco",
    "Le Havre AC": "Le Havre",
    "Paris Saint-Germain": "Paris SG",
    "Stade Rennais": "Rennes",
}

TIP_OPTIONS: list[tuple[str, str, str]] = [
    ("1", "Výhra domácich", "Výhra domáceho tímu"),
    ("1X", "Domáci neprehrajú", "Výhra domácich alebo remíza"),
    ("X", "Remíza", "Remíza"),
    ("X2", "Hostia neprehrajú", "Remíza alebo výhra hosťujúceho tímu"),
    ("2", "Výhra hostí", "Výhra hosťujúceho tímu"),
]

TIP_LABELS: dict[str, str] = {code: label for code, label, _ in TIP_OPTIONS}


def format_tip_text(tip_code: str, home: str, away: str) -> str:
    """Vráti čitateľný popis tipu s konkrétnym menom tímu."""
    if tip_code == "1":
        return f"{home} – výhra (1)"
    if tip_code == "1X":
        return f"{home} – výhra / remíza (1X)"
    if tip_code == "X":
        return "Remíza (X)"
    if tip_code == "X2":
        return f"{away} – výhra / remíza (X2)"
    if tip_code == "2":
        return f"{away} – výhra (2)"
    return tip_code


def normalize_espn_team(name: str) -> str:
    """Prevedie názov tímu z ESPN na názov používaný v našich ratingoch."""
    return ESPN_TEAM_ALIASES.get(name, name)


def _parse_american_to_decimal(raw_odds: object) -> float | None:
    """Prevedie americký kurz (napr. '+285', -135) na európsky desatinný kurz."""
    if raw_odds is None:
        return None
    try:
        val = int(str(raw_odds).strip().replace("+", ""))
    except (TypeError, ValueError):
        return None
    if val == 0:
        return None
    dec = (1.0 + val / 100.0) if val > 0 else (1.0 + 100.0 / abs(val))
    dec = round(dec, 2)
    return dec if dec >= 1.01 else None


def _extract_espn_odds(comp: dict) -> dict | None:
    """Vytiahne reálne kurzy (1, 1X, X, X2, 2) z ESPN scoreboard objektu."""
    odds_list = comp.get("odds")
    if not isinstance(odds_list, list) or not odds_list:
        return None
    odds_obj = odds_list[0]
    if not isinstance(odds_obj, dict):
        return None

    ml = odds_obj.get("moneyline") or {}

    def _pick_ml(side: str, fallback_key: str) -> float | None:
        side_obj = ml.get(side) if isinstance(ml, dict) else None
        if isinstance(side_obj, dict):
            for phase in ("close", "open"):
                raw = (side_obj.get(phase) or {}).get("odds")
                parsed = _parse_american_to_decimal(raw)
                if parsed is not None:
                    return parsed
        fb_obj = odds_obj.get(fallback_key)
        if isinstance(fb_obj, dict):
            return _parse_american_to_decimal(fb_obj.get("moneyLine"))
        return None

    o1 = _pick_ml("home", "homeTeamOdds")
    ox = _pick_ml("draw", "drawOdds")
    o2 = _pick_ml("away", "awayTeamOdds")
    if o1 is None or ox is None or o2 is None:
        return None

    o1x = round(max(1.01, 1.0 / (1.0 / o1 + 1.0 / ox)), 2)
    ox2 = round(max(1.01, 1.0 / (1.0 / ox + 1.0 / o2)), 2)
    provider_name = (odds_obj.get("provider") or {}).get("name") or "Bookmaker"
    return {
        "1": o1,
        "1X": o1x,
        "X": ox,
        "X2": ox2,
        "2": o2,
        "provider": str(provider_name),
    }


def _fetch_espn_day(code: str, day_str: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard?dates={day_str}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("events", [])
    except Exception:
        return []


def fetch_next_match_per_team(league: str, days_ahead: int = 14) -> list[dict]:
    """Vráti 1 najbližší neodohraný zápas pre každý tím zvolenej ligy."""
    code = ESPN_LEAGUE_CODES.get(league)
    if not code:
        return []

    today = date.today()
    day_strs = [(today + timedelta(days=i)).strftime("%Y%m%d") for i in range(days_ahead)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as ex:
        batches = list(ex.map(lambda d: _fetch_espn_day(code, d), day_strs))

    now_utc = datetime.now(timezone.utc)
    local_tz = ZoneInfo("Europe/Bratislava")
    raw_fixtures: list[dict] = []
    seen_event_ids: set[str] = set()

    for events in batches:
        for ev in events:
            ev_id = str(ev.get("id", ""))
            if not ev_id or ev_id in seen_event_ids:
                continue
            status_name = ev.get("status", {}).get("type", {}).get("name", "")
            if status_name != "STATUS_SCHEDULED":
                continue

            iso_date = ev.get("date", "")
            try:
                dt_utc = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
            except ValueError:
                continue
            if dt_utc <= now_utc:
                continue

            comps = ev.get("competitions", [])
            if not comps:
                continue
            competitors = comps[0].get("competitors", [])
            home_raw = next((c["team"]["displayName"] for c in competitors if c.get("homeAway") == "home"), None)
            away_raw = next((c["team"]["displayName"] for c in competitors if c.get("homeAway") == "away"), None)
            if not home_raw or not away_raw:
                continue

            seen_event_ids.add(ev_id)
            dt_local = dt_utc.astimezone(local_tz)
            raw_fixtures.append(
                {
                    "event_id": ev_id,
                    "league": league,
                    "kickoff_utc": dt_utc,
                    "kickoff_utc_iso": dt_utc.isoformat(),
                    "kickoff_str": dt_local.strftime("%d. %m. %Y · %H:%M"),
                    "match_date": dt_local.strftime("%Y-%m-%d"),
                    "home": normalize_espn_team(home_raw),
                    "away": normalize_espn_team(away_raw),
                    "bookmaker_odds": _extract_espn_odds(comps[0]),
                }
            )

    raw_fixtures.sort(key=lambda x: x["kickoff_utc"])

    # Vyberieme presne 1 najbližší zápas pre každý tím
    assigned_teams: set[str] = set()
    next_per_team: list[dict] = []
    for fx in raw_fixtures:
        if fx["home"] in assigned_teams or fx["away"] in assigned_teams:
            continue
        assigned_teams.add(fx["home"])
        assigned_teams.add(fx["away"])
        next_per_team.append(fx)

    return next_per_team


def load_balance(path: Path = WALLET_JSON) -> float:
    """Načíta aktuálny zostatok na účte v EUR (predvolene 100.00 €)."""
    if not path.exists():
        return INITIAL_BALANCE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        val = float(data.get("balance", INITIAL_BALANCE))
        return round(max(0.0, val), 2)
    except (json.JSONDecodeError, OSError, ValueError, TypeError):
        return INITIAL_BALANCE


def save_balance(balance: float, path: Path = WALLET_JSON) -> None:
    """Zapíše aktuálny zostatok na účte v EUR."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"balance": round(max(0.0, float(balance)), 2)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def tip_fair_odds(tip_code: str, probs: tuple[float, float, float]) -> float:
    """Vypočíta férový kurz z pravdepodobností (H, D, A) pre daný tip."""
    p_h, p_d, p_a = probs
    prob_map = {
        "1": p_h,
        "1X": p_h + p_d,
        "X": p_d,
        "X2": p_d + p_a,
        "2": p_a,
    }
    p = max(0.01, min(0.99, float(prob_map.get(tip_code, 0.33))))
    return round(1.0 / p, 2)


def is_match_upcoming(tip: dict, now_utc: datetime | None = None) -> bool:
    """Vráti True, iba ak zápas ešte nebol vyhodnotený a jeho výkop je v budúcnosti."""
    if tip.get("actual_ftr") is not None:
        return False
    iso = tip.get("kickoff_utc_iso")
    if not iso:
        return False
    try:
        kickoff = datetime.fromisoformat(str(iso))
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        ref_now = now_utc or datetime.now(timezone.utc)
        return ref_now < kickoff
    except ValueError:
        return False


def can_cancel_tip(tip: dict, now_utc: datetime | None = None) -> bool:
    """Podané tipy sú záväzné a nedajú sa stornovať (ochrana proti podvádzaniu)."""
    return False


def load_journal_tips(path: Path = TIPS_JOURNAL_JSON) -> list[dict]:
    """Načíta uložené tipy z Tipérskeho denníka."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_journal_tips(tips: list[dict], path: Path = TIPS_JOURNAL_JSON) -> None:
    """Zapíše tipy Tipérskeho denníka do JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tips, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_state(
    state: dict | None,
    path: Path,
    wallet_path: Path,
) -> tuple[list[dict], float]:
    if state is not None:
        tips = state.setdefault("tips", [])
        bal = round(max(0.0, float(state.get("balance", INITIAL_BALANCE))), 2)
        return tips, bal
    return load_journal_tips(path), load_balance(wallet_path)


def _write_state(
    tips: list[dict],
    balance: float,
    state: dict | None,
    path: Path,
    wallet_path: Path,
) -> None:
    clean_bal = round(max(0.0, float(balance)), 2)
    if state is not None:
        state["tips"] = tips
        state["balance"] = clean_bal
        return
    save_journal_tips(tips, path)
    save_balance(clean_bal, wallet_path)


def save_fixture_tip(
    *,
    league: str,
    season: str,
    home: str,
    away: str,
    kickoff_str: str,
    match_date: str,
    tip_code: str,
    stake: float = 10.0,
    odds: float = 2.0,
    kickoff_utc_iso: str = "",
    odds_source: str = "Model",
    path: Path = TIPS_JOURNAL_JSON,
    wallet_path: Path = WALLET_JSON,
    state: dict | None = None,
) -> tuple[bool, str, dict | None]:
    """Uloží záväzný tip pre budúci zápas a odráta vklad zo zostatku."""
    if tip_code not in TIP_LABELS:
        return False, f"Neplatný tip: {tip_code}", None

    stake_val = round(float(stake), 2)
    if stake_val < 1.0 or stake_val > 100.0:
        return False, "Vklad musí byť od 1.00 € do 100.00 €.", None

    odds_val = round(float(odds), 2)
    if odds_val < 1.01 or odds_val > 100.0:
        return False, "Neplatný kurz zápasu.", None

    if not is_match_upcoming({"actual_ftr": None, "kickoff_utc_iso": kickoff_utc_iso}):
        return False, "Zápas už začal alebo nemá platný čas výkopu – tip sa už nedá podať.", None

    tips, balance = _read_state(state, path, wallet_path)
    now_str = datetime.now().strftime("%d. %m. %Y %H:%M")

    for tip in tips:
        if (
            tip.get("league") == league
            and tip.get("home") == home
            and tip.get("away") == away
            and tip.get("match_date") == match_date
        ):
            return False, "Na tento zápas už máš podaný záväzný tip – nedá sa zmeniť ani stornovať.", None

    if stake_val > balance:
        return False, f"Nedostatok prostriedkov na účte (zostatok {balance:.2f} €).", None

    new_balance = round(balance - stake_val, 2)
    entry = {
        "id": uuid.uuid4().hex[:10],
        "created_at": now_str,
        "league": league,
        "season": season,
        "home": home,
        "away": away,
        "kickoff_str": kickoff_str,
        "kickoff_utc_iso": kickoff_utc_iso,
        "match_date": match_date,
        "tip_code": tip_code,
        "stake": stake_val,
        "odds": odds_val,
        "potential_win": round(stake_val * odds_val, 2),
        "payout": None,
        "actual_ftr": None,
        "actual_score": None,
        "archived": False,
        "odds_source": odds_source,
        "odds_recalculated_real": odds_source != "Model",
    }
    tips.insert(0, entry)
    _write_state(tips, new_balance, state, path, wallet_path)
    return True, "Tip uložený (záväzný).", entry


def cancel_journal_tip(
    tip_id: str,
    path: Path = TIPS_JOURNAL_JSON,
    wallet_path: Path = WALLET_JSON,
    now_utc: datetime | None = None,
    state: dict | None = None,
) -> tuple[bool, str]:
    """Storno je zablokované: podané tipy sú záväzné, aby používatelia nemohli podvádzať."""
    return False, "Podaný tip je záväzný a nedá sa stornovať."


def delete_journal_tip(
    tip_id: str,
    path: Path = TIPS_JOURNAL_JSON,
    state: dict | None = None,
) -> None:
    """Skryje už vyhodnotený tip z histórie UI, no ponechá ho v štatistikách leaderboardu."""
    if state is not None:
        for t in state.get("tips", []):
            if t.get("id") == tip_id and t.get("actual_ftr") in ("H", "D", "A"):
                t["archived"] = True
        return
    tips = load_journal_tips(path)
    for t in tips:
        if t.get("id") == tip_id and t.get("actual_ftr") in ("H", "D", "A"):
            t["archived"] = True
    save_journal_tips(tips, path)


def reset_wallet_and_tips(
    path: Path = TIPS_JOURNAL_JSON,
    wallet_path: Path = WALLET_JSON,
    state: dict | None = None,
) -> None:
    """Obnoví zostatok na 100.00 € a vymaže všetky tipy."""
    if state is not None:
        state["settled_ids"] = []
        state["v"] = 2
    _write_state([], INITIAL_BALANCE, state, path, wallet_path)


def sanitize_nickname(raw: str, fallback_id: str = "") -> str:
    """Očistí prezývku používateľa pre zobrazenie na leaderboarde."""
    cleaned = " ".join(str(raw or "").strip().split())[:24]
    if cleaned:
        return cleaned
    return f"Tipér #{fallback_id[:4]}" if fallback_id else "Tipér"


def ensure_player_identity(state: dict) -> None:
    """Zabezpečí, že relácia má unikátne `player_id` a predvolenú prezývku."""
    pid = str(state.get("player_id") or "").strip()
    if not pid:
        pid = uuid.uuid4().hex[:12]
        state["player_id"] = pid
    if not state.get("nickname"):
        state["nickname"] = f"Tipér #{pid[:4]}"
    state["nickname_set"] = bool(state.get("nickname_set", False))


def _canonical_balance(tips: list[dict]) -> float:
    total_stakes = sum(float(t.get("stake", 0.0)) for t in tips)
    total_payouts = sum(
        float(t.get("payout") or 0.0)
        for t in tips
        if t.get("actual_ftr") in ("H", "D", "A")
    )
    return round(max(0.0, INITIAL_BALANCE - total_stakes + total_payouts), 2)


def compute_player_summary(state: dict) -> dict:
    """Vypočíta štatistiky používateľa pre leaderboard."""
    ensure_player_identity(state)
    tips = state.get("tips", [])
    raw_balance = round(max(0.0, float(state.get("balance", INITIAL_BALANCE))), 2)
    balance = min(raw_balance, _canonical_balance(tips))
    in_play = round(sum(float(t.get("stake", 0.0)) for t in tips if t.get("actual_ftr") is None), 2)
    resolved = [t for t in tips if t.get("actual_ftr") in ("H", "D", "A")]
    hits = sum(1 for t in resolved if is_tip_hit(t.get("tip_code", ""), t.get("actual_ftr", "")))
    resolved_count = len(resolved)
    total_tips = len(tips)
    total_value = round(balance + in_play, 2)
    profit = round(total_value - INITIAL_BALANCE, 2)
    accuracy = round((hits / resolved_count) * 100.0, 1) if resolved_count else 0.0
    return {
        "player_id": state["player_id"],
        "nickname": sanitize_nickname(state.get("nickname", ""), state["player_id"]),
        "balance": balance,
        "in_play": in_play,
        "total_value": total_value,
        "profit": profit,
        "hits": hits,
        "resolved": resolved_count,
        "total_tips": total_tips,
        "accuracy": accuracy,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def sync_user_to_leaderboard(state: dict, path: Path = LEADERBOARD_JSON, force: bool = False) -> bool:
    """Zapíše alebo aktualizuje záznam používateľa na zdieľanom leaderboarde."""
    ensure_player_identity(state)
    is_participant = bool(state.get("tips")) or bool(state.get("nickname_set"))
    with _LEADERBOARD_LOCK:
        entries: dict[str, dict] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    entries = loaded
            except (json.JSONDecodeError, OSError):
                entries = {}

        pid = state["player_id"]
        if not force and not is_participant and pid not in entries:
            return False

        entries[pid] = compute_player_summary(state)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
        return True


def load_leaderboard(sort_by: str = "total_value", path: Path = LEADERBOARD_JSON) -> list[dict]:
    """Načíta a zoradí rebríček používateľov."""
    with _LEADERBOARD_LOCK:
        if not path.exists():
            return []
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return []
        if not isinstance(loaded, dict):
            return []
        rows = [dict(v) for v in loaded.values() if isinstance(v, dict)]

    if sort_by == "balance":
        rows.sort(key=lambda r: (-float(r.get("balance", 0.0)), -float(r.get("total_value", 0.0)), -int(r.get("hits", 0))))
    elif sort_by == "accuracy":
        rows.sort(
            key=lambda r: (
                0 if int(r.get("resolved", 0)) > 0 else 1,
                -float(r.get("accuracy", 0.0)),
                -int(r.get("hits", 0)),
                -float(r.get("total_value", 0.0)),
            )
        )
    else:
        rows.sort(
            key=lambda r: (
                -float(r.get("total_value", 0.0)),
                -int(r.get("hits", 0)),
                -float(r.get("accuracy", 0.0)),
                -int(r.get("resolved", 0)),
            )
        )
    return rows


def migrate_legacy_dennik_state(parsed_ls: dict) -> tuple[dict, bool]:
    """Zmigruje starý stav denníka z LocalStorage na v2 bez zdvojených výhier."""
    raw_tips = parsed_ls.get("tips")
    tips_in = raw_tips if isinstance(raw_tips, list) else []

    seen_ids: set[str] = set()
    tips: list[dict] = []
    for t in tips_in:
        if not isinstance(t, dict):
            continue
        tid = t.get("id")
        if tid and tid in seen_ids:
            continue
        if tid:
            seen_ids.add(tid)
        tips.append(dict(t))

    settled_ids: set[str] = set(parsed_ls.get("settled_ids", [])) if isinstance(parsed_ls.get("settled_ids"), list) else set()
    for t in tips:
        actual = t.get("actual_ftr")
        if actual in ("H", "D", "A"):
            stake_v = float(t.get("stake", 0.0))
            odds_v = float(t.get("odds", 1.0))
            t["payout"] = round(stake_v * odds_v, 2) if (stake_v > 0 and is_tip_hit(t.get("tip_code", ""), actual)) else 0.0
            if t.get("id"):
                settled_ids.add(t["id"])

    raw_bal = parsed_ls.get("balance", INITIAL_BALANCE)
    try:
        balance = round(max(0.0, float(raw_bal)), 2)
    except (TypeError, ValueError):
        balance = INITIAL_BALANCE

    version = int(parsed_ls.get("v", 1)) if str(parsed_ls.get("v", 1)).isdigit() else 1
    migrated = False
    if version < 2:
        recomputed = _canonical_balance(tips)
        if balance > recomputed:
            balance = recomputed
        migrated = True
    else:
        recomputed = _canonical_balance(tips)
        if balance > recomputed:
            balance = recomputed
            migrated = True

    out = {
        "v": 2,
        "player_id": str(parsed_ls.get("player_id") or "").strip(),
        "nickname": str(parsed_ls.get("nickname") or "").strip(),
        "nickname_set": bool(parsed_ls.get("nickname_set", False)),
        "balance": balance,
        "tips": tips,
        "settled_ids": sorted(settled_ids),
    }
    ensure_player_identity(out)
    return out, migrated


def is_tip_hit(tip_code: str, actual_ftr: str) -> bool:
    """Overí, či tip (1, 1X, X, X2, 2) vyšiel pri skutočnom výsledku (H, D, A)."""
    if tip_code == "1":
        return actual_ftr == "H"
    if tip_code == "1X":
        return actual_ftr in ("H", "D")
    if tip_code == "X":
        return actual_ftr == "D"
    if tip_code == "X2":
        return actual_ftr in ("D", "A")
    if tip_code == "2":
        return actual_ftr == "A"
    return False


def _settle_tip(tip: dict, ftr: str, score_str: str) -> float:
    """Zapíše výsledok zápasu do tipu a vráti vyplatenú sumu."""
    tip["actual_ftr"] = ftr
    tip["actual_score"] = score_str
    stake_val = float(tip.get("stake", 0.0))
    odds_val = float(tip.get("odds", 1.0))
    if stake_val > 0 and is_tip_hit(tip.get("tip_code", ""), ftr):
        payout = round(stake_val * odds_val, 2)
    else:
        payout = 0.0
    tip["payout"] = payout
    return payout


def _fetch_espn_finished_results(tips: list[dict]) -> dict[tuple[str, str, str], list[tuple[date, str, str]]]:
    """Stiahne ukončené výsledky z ESPN API pre nevyhodnotené tipy po výkope."""
    local_tz = ZoneInfo("Europe/Bratislava")
    now_utc = datetime.now(timezone.utc)
    queries: set[tuple[str, str, str]] = set()

    for tip in tips:
        if tip.get("actual_ftr") is not None:
            continue
        if is_match_upcoming(tip, now_utc=now_utc):
            continue
        league = tip.get("league", "")
        code = ESPN_LEAGUE_CODES.get(league)
        if not code:
            continue
        day_candidates: set[str] = set()
        m_date = tip.get("match_date", "")
        if m_date:
            try:
                d_obj = date.fromisoformat(m_date)
                day_candidates.add(d_obj.strftime("%Y%m%d"))
                day_candidates.add((d_obj - timedelta(days=1)).strftime("%Y%m%d"))
            except ValueError:
                pass
        iso = tip.get("kickoff_utc_iso", "")
        if iso:
            try:
                dt_u = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
                day_candidates.add(dt_u.strftime("%Y%m%d"))
            except ValueError:
                pass
        for d_str in day_candidates:
            queries.add((league, code, d_str))

    if not queries:
        return {}

    query_list = list(queries)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        batches = list(ex.map(lambda q: _fetch_espn_day(q[1], q[2]), query_list))

    results: dict[tuple[str, str, str], list[tuple[date, str, str]]] = {}
    for (league, _, _), events in zip(query_list, batches):
        for ev in events:
            st_type = ev.get("status", {}).get("type", {})
            if not st_type.get("completed"):
                continue
            comps = ev.get("competitions", [])
            if not comps:
                continue
            competitors = comps[0].get("competitors", [])
            home_comp = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_comp = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_comp or not away_comp:
                continue
            try:
                h_score = int(home_comp["score"])
                a_score = int(away_comp["score"])
                ev_date = datetime.fromisoformat(ev["date"].replace("Z", "+00:00")).astimezone(local_tz).date()
            except (KeyError, TypeError, ValueError):
                continue

            home = normalize_espn_team(home_comp["team"]["displayName"])
            away = normalize_espn_team(away_comp["team"]["displayName"])
            ftr = "H" if h_score > a_score else ("D" if h_score == a_score else "A")
            results.setdefault((league, home, away), []).append((ev_date, ftr, f"{h_score}:{a_score}"))
    return results


def _real_odds_for_tip(tip_code: str, row: pd.Series) -> tuple[float, str] | None:
    """Vypočíta reálny kurz (Bet365 alebo Pinnacle fallback) pre daný tip z riadku `matches`."""
    pairs = [
        ("Bet365", ("odds_h", "odds_d", "odds_a")),
        ("Pinnacle", ("ps_h", "ps_d", "ps_a")),
    ]
    for src_name, (ch, cd, ca) in pairs:
        try:
            o1 = float(row.get(ch))
            ox = float(row.get(cd))
            o2 = float(row.get(ca))
        except (TypeError, ValueError):
            continue
        if not (pd.notna(o1) and pd.notna(ox) and pd.notna(o2)) or min(o1, ox, o2) <= 1.0:
            continue
        if tip_code == "1":
            return round(o1, 2), src_name
        if tip_code == "X":
            return round(ox, 2), src_name
        if tip_code == "2":
            return round(o2, 2), src_name
        if tip_code == "1X":
            return round(max(1.01, 1.0 / (1.0 / o1 + 1.0 / ox)), 2), src_name
        if tip_code == "X2":
            return round(max(1.01, 1.0 / (1.0 / ox + 1.0 / o2)), 2), src_name
    return None


def recalculate_tips_with_real_odds(
    state: dict,
    matches_by_league: dict[str, pd.DataFrame],
) -> bool:
    """Prepočíta doterajšie tipy zadané ešte podľa modelových kurzov na reálne kurzy (Bet365 / Pinnacle)."""
    tips = state.get("tips", [])
    if not tips:
        return False

    changed = False
    delta_payout = 0.0

    for tip in tips:
        if tip.get("odds_recalculated_real"):
            continue
        if str(tip.get("odds_source", "")).lower() not in ("", "model"):
            tip["odds_recalculated_real"] = True
            changed = True
            continue

        df = matches_by_league.get(tip.get("league", ""))
        if df is None or df.empty:
            continue

        cand = df[
            (df["season"].astype(str) == str(tip.get("season")))
            & (df["home_team"] == tip.get("home"))
            & (df["away_team"] == tip.get("away"))
        ]
        if tip.get("match_date"):
            target_dt = pd.to_datetime(tip["match_date"], errors="coerce")
            if pd.notna(target_dt):
                cand = cand[pd.to_datetime(cand["date"]) >= target_dt - pd.Timedelta(days=2)]
        if cand.empty:
            continue

        row = cand.sort_values("date").iloc[0]
        res_odds = _real_odds_for_tip(tip.get("tip_code", ""), row)
        if res_odds is None:
            continue
        real_odds, src_name = res_odds
        stake_val = float(tip.get("stake", 0.0))

        tip["odds"] = real_odds
        tip["potential_win"] = round(stake_val * real_odds, 2)
        tip["odds_source"] = src_name
        tip["odds_recalculated_real"] = True

        actual = tip.get("actual_ftr")
        if actual in ("H", "D", "A"):
            old_payout = float(tip.get("payout") or 0.0)
            new_payout = round(stake_val * real_odds, 2) if (stake_val > 0 and is_tip_hit(tip.get("tip_code", ""), actual)) else 0.0
            tip["payout"] = new_payout
            delta_payout += (new_payout - old_payout)

        changed = True

    if changed and delta_payout != 0.0:
        cur_bal = float(state.get("balance", INITIAL_BALANCE))
        new_bal = round(max(0.0, cur_bal + delta_payout), 2)
        state["balance"] = min(new_bal, _canonical_balance(tips))

    return changed


def resolve_journal_tips(
    tips: list[dict],
    matches_by_league: dict[str, pd.DataFrame],
    wallet_path: Path = WALLET_JSON,
    fetch_espn: bool = True,
    tips_path: Path | None = None,
    state: dict | None = None,
) -> tuple[list[dict], bool]:
    """Automaticky vyhodnotí tipy podľa odohraných zápasov v `matches` alebo ESPN API a pripíše výhru."""
    espn_results: dict[tuple[str, str, str], list[tuple[date, str, str]]] = {}
    if fetch_espn and any(t.get("actual_ftr") is None and not is_match_upcoming(t) for t in tips):
        espn_results = _fetch_espn_finished_results(tips)

    with _JOURNAL_LOCK:
        # Ak sa pracuje so súborom na disku, znova ho načítame pod zámkom,
        # aby súbežný rerun nevyhodnotil ten istý tip dvakrát.
        if state is not None:
            tips = state.setdefault("tips", [])
            balance = round(max(0.0, float(state.get("balance", INITIAL_BALANCE))), 2)
            settled_ids = set(state.setdefault("settled_ids", []))
        else:
            if tips_path is not None and tips_path.exists():
                tips = load_journal_tips(tips_path)
            balance = load_balance(wallet_path)
            settled_ids = set()

        changed = False
        balance_changed = False

        for tip in tips:
            if tip.get("actual_ftr") is not None or tip.get("id") in settled_ids:
                continue
            df = matches_by_league.get(tip.get("league", ""))
            if df is not None and not df.empty:
                cand = df[
                    (df["season"].astype(str) == str(tip.get("season")))
                    & (df["home_team"] == tip.get("home"))
                    & (df["away_team"] == tip.get("away"))
                ]
                if tip.get("match_date"):
                    target_dt = pd.to_datetime(tip["match_date"], errors="coerce")
                    if pd.notna(target_dt):
                        cand = cand[pd.to_datetime(cand["date"]) >= target_dt - pd.Timedelta(days=2)]

                if not cand.empty:
                    row = cand.sort_values("date").iloc[0]
                    payout = _settle_tip(tip, str(row["ftr"]), f"{int(row['fthg'])}:{int(row['ftag'])}")
                    if tip.get("id"):
                        settled_ids.add(tip["id"])
                    if payout > 0:
                        balance = round(balance + payout, 2)
                        balance_changed = True
                    changed = True
                    continue

            if espn_results and not is_match_upcoming(tip):
                key = (tip.get("league", ""), tip.get("home", ""), tip.get("away", ""))
                candidates = espn_results.get(key, [])
                if not candidates:
                    continue
                tip_date_str = tip.get("match_date", "")
                matched = None
                if tip_date_str:
                    try:
                        tip_d = date.fromisoformat(tip_date_str)
                        matched = next((c for c in candidates if abs((c[0] - tip_d).days) <= 2), None)
                    except ValueError:
                        matched = candidates[0]
                else:
                    matched = candidates[0]

                if matched:
                    _, ftr, score_str = matched
                    payout = _settle_tip(tip, ftr, score_str)
                    if tip.get("id"):
                        settled_ids.add(tip["id"])
                    if payout > 0:
                        balance = round(balance + payout, 2)
                        balance_changed = True
                    changed = True

        if state is not None:
            state["tips"] = tips
            state["settled_ids"] = sorted(settled_ids)
            if balance_changed:
                state["balance"] = balance
        else:
            if changed and tips_path is not None:
                save_journal_tips(tips, tips_path)
            if balance_changed:
                save_balance(balance, wallet_path)
        return tips, changed

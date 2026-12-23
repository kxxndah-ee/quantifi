"""
Real Trade Execution Journal Manager & Empirical Feedback Analyzer.
Allows users to log actual buy/sell executions (stock, entry date/time/price,
exit date/time/price, strategy, exit reason) inside the app, enriches entries
with Point-in-Time market indicators when available, and produces actionable
time-of-day / holding-duration / strategy feedback consumed by the AI optimizer.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import base64
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

from src.database.models import DATA_DIR, DB_PATH, get_db_connection, get_now_kst, init_db
from src.core.execution import calculate_net_trade_return

USER_TRADES_JSON_PATH = os.path.join(DATA_DIR, "user_trades.json")
_DEFAULT_GITHUB_REPO = "kxxndah-ee/quantifi"
_DEFAULT_GITHUB_DATA_BRANCH = "user-data"
_GITHUB_TRADES_PATH = "data/user_trades.json"

_HYDRATED_DEFAULT_DB = False
_CURRENT_TRADE_REV_MS = 0
_LAST_GITHUB_SYNC_STATUS = "unconfigured"


def _is_default_db(db_path: str) -> bool:
    try:
        return os.path.abspath(db_path) == os.path.abspath(DB_PATH)
    except Exception:
        return db_path == DB_PATH


def _get_secret_or_env(name: str, default: str = "") -> str:
    val = os.environ.get(name, "").strip()
    if val:
        return val
    try:
        import streamlit as st
        if hasattr(st, "secrets") and name in st.secrets:
            s_val = str(st.secrets[name]).strip()
            if s_val:
                return s_val
    except Exception:
        pass
    return default


def _get_github_sync_config() -> Tuple[str, str, str]:
    """Returns (token, repo, branch) for durable GitHub data-branch sync."""
    token = _get_secret_or_env("GITHUB_TOKEN") or _get_secret_or_env("GH_TOKEN")
    repo = _get_secret_or_env("GITHUB_REPO", _DEFAULT_GITHUB_REPO)
    branch = _get_secret_or_env("GITHUB_DATA_BRANCH", _DEFAULT_GITHUB_DATA_BRANCH)
    return token, repo, branch


def is_github_trade_sync_configured() -> bool:
    token, repo, _ = _get_github_sync_config()
    return bool(token and repo and "/" in repo)


def _parse_trades_json_blob(raw_obj: Any) -> Tuple[int, List[Dict[str, Any]]]:
    """
    Parses either v2 envelope `{"schema_version": 2, "updated_at_ms": ..., "rows": [...]}`
    or legacy list `[...]`. Returns `(updated_at_ms, rows)`.
    """
    if isinstance(raw_obj, dict):
        rows = raw_obj.get("rows")
        rev_ms = int(raw_obj.get("updated_at_ms") or 0)
        if isinstance(rows, list):
            return max(0, rev_ms), [r for r in rows if isinstance(r, dict)]
        return max(0, rev_ms), []
    if isinstance(raw_obj, list):
        return 0, [r for r in raw_obj if isinstance(r, dict)]
    return 0, []


def _read_local_trades_json(json_path: str = USER_TRADES_JSON_PATH) -> Tuple[int, List[Dict[str, Any]], bool]:
    if not json_path or not os.path.exists(json_path):
        return 0, [], False
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            raw_obj = json.load(f)
        rev_ms, rows = _parse_trades_json_blob(raw_obj)
        return rev_ms, rows, True
    except Exception:
        return 0, [], False


def _github_api_request(
    method: str,
    url: str,
    token: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 6.0,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "quantifi-trade-journal-sync",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    data_bytes = None
    if payload is not None:
        data_bytes = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = None
        return int(e.code), body
    except Exception:
        return 0, None


def _ensure_github_data_branch(token: str, repo: str, branch: str) -> bool:
    """Ensures the dedicated data branch exists on GitHub (branched from default main)."""
    ref_url = f"https://api.github.com/repos/{repo}/git/ref/heads/{urllib.parse.quote(branch, safe='')}"
    status, _ = _github_api_request("GET", ref_url, token)
    if status == 200:
        return True
    if status != 404:
        return False

    main_url = f"https://api.github.com/repos/{repo}/git/ref/heads/main"
    m_status, m_body = _github_api_request("GET", main_url, token)
    if m_status != 200 or not isinstance(m_body, dict):
        return False
    base_sha = (m_body.get("object") or {}).get("sha")
    if not base_sha:
        return False

    create_url = f"https://api.github.com/repos/{repo}/git/refs"
    c_status, _ = _github_api_request(
        "POST",
        create_url,
        token,
        payload={"ref": f"refs/heads/{branch}", "sha": base_sha},
    )
    return c_status in (200, 201, 422)


def _fetch_trades_from_github() -> Optional[Tuple[int, List[Dict[str, Any]]]]:
    """Fetches durable `data/user_trades.json` from the dedicated GitHub data branch."""
    global _LAST_GITHUB_SYNC_STATUS
    token, repo, branch = _get_github_sync_config()
    if not token or not repo:
        _LAST_GITHUB_SYNC_STATUS = "unconfigured"
        return None
    url = (
        f"https://api.github.com/repos/{repo}/contents/{_GITHUB_TRADES_PATH}"
        f"?ref={urllib.parse.quote(branch, safe='')}"
    )
    status, body = _github_api_request("GET", url, token, timeout=5.0)
    if status == 200 and isinstance(body, dict) and body.get("content"):
        try:
            decoded = base64.b64decode(str(body["content"])).decode("utf-8")
            rev_ms, rows = _parse_trades_json_blob(json.loads(decoded))
            _LAST_GITHUB_SYNC_STATUS = "synced"
            return rev_ms, rows
        except Exception:
            _LAST_GITHUB_SYNC_STATUS = "parse_error"
            return None
    if status == 404:
        _LAST_GITHUB_SYNC_STATUS = "ready_empty"
    elif status in (401, 403):
        _LAST_GITHUB_SYNC_STATUS = "auth_error"
    else:
        _LAST_GITHUB_SYNC_STATUS = "offline"
    return None


def _push_trades_to_github(envelope: Dict[str, Any]) -> bool:
    """Commits `data/user_trades.json` to the dedicated GitHub data branch (no main redeploy)."""
    global _LAST_GITHUB_SYNC_STATUS
    token, repo, branch = _get_github_sync_config()
    if not token or not repo:
        _LAST_GITHUB_SYNC_STATUS = "unconfigured"
        return False
    if not _ensure_github_data_branch(token, repo, branch):
        _LAST_GITHUB_SYNC_STATUS = "branch_error"
        return False

    get_url = (
        f"https://api.github.com/repos/{repo}/contents/{_GITHUB_TRADES_PATH}"
        f"?ref={urllib.parse.quote(branch, safe='')}"
    )
    put_url = f"https://api.github.com/repos/{repo}/contents/{_GITHUB_TRADES_PATH}"
    content_b64 = base64.b64encode(
        json.dumps(envelope, ensure_ascii=False, indent=2).encode("utf-8")
    ).decode("ascii")

    for _attempt in range(2):
        g_status, g_body = _github_api_request("GET", get_url, token, timeout=5.0)
        sha = g_body.get("sha") if (g_status == 200 and isinstance(g_body, dict)) else None
        payload: Dict[str, Any] = {
            "message": f"chore: sync user trade journal ({len(envelope.get('rows', []))} trades) [skip ci]",
            "content": content_b64,
            "branch": branch,
        }
        if sha:
            payload["sha"] = sha
        p_status, _ = _github_api_request("PUT", put_url, token, payload=payload, timeout=7.0)
        if p_status in (200, 201):
            _LAST_GITHUB_SYNC_STATUS = "synced"
            return True
        if p_status != 409:
            _LAST_GITHUB_SYNC_STATUS = "auth_error" if p_status in (401, 403) else "push_error"
            return False
    _LAST_GITHUB_SYNC_STATUS = "conflict"
    return False


def _query_all_trade_rows_raw(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT entry_date, COALESCE(entry_time, '') AS entry_time,
                   code, name, entry_price, shares,
                   exit_date, COALESCE(exit_time, '') AS exit_time,
                   exit_price, pnl_amount, return_pct,
                   COALESCE(exit_reason, '') AS exit_reason,
                   COALESCE(strategy_mode, '실시간 당일 단타') AS strategy_mode,
                   hold_minutes, entry_rsi, entry_vol_ratio,
                   entry_open_gap_pct, entry_val_krw, entry_score,
                   COALESCE(trading_cost, 0) AS trading_cost,
                   COALESCE(commission, 0) AS commission,
                   COALESCE(tax, 0) AS tax,
                   COALESCE(notes, '') AS notes, created_at
            FROM trade_executions
            ORDER BY id ASC
            """
        )
        return [dict(r) for r in cursor.fetchall()]


def _write_rows_into_sqlite(records: List[Dict[str, Any]], db_path: str = DB_PATH) -> int:
    """Replaces all rows in SQLite `trade_executions` inside a single atomic transaction."""
    init_db(db_path)
    restored = 0
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM trade_executions")
        for rec in records:
            if not isinstance(rec, dict) or not rec.get("entry_date") or not rec.get("code"):
                continue
            cursor.execute(
                """
                INSERT INTO trade_executions (
                    entry_date, entry_time, code, name, entry_price, shares,
                    exit_date, exit_time, exit_price, pnl_amount, return_pct,
                    exit_reason, strategy_mode, hold_minutes,
                    entry_rsi, entry_vol_ratio, entry_open_gap_pct, entry_val_krw, entry_score,
                    trading_cost, commission, tax,
                    notes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.get("entry_date"),
                    rec.get("entry_time", ""),
                    str(rec.get("code")),
                    str(rec.get("name", rec.get("code"))),
                    float(rec.get("entry_price", 0.0) or 0.0),
                    max(1, int(rec.get("shares", 1) or 1)),
                    rec.get("exit_date"),
                    rec.get("exit_time", ""),
                    float(rec["exit_price"]) if rec.get("exit_price") not in (None, "") else None,
                    float(rec["pnl_amount"]) if rec.get("pnl_amount") not in (None, "") else None,
                    float(rec["return_pct"]) if rec.get("return_pct") not in (None, "") else None,
                    rec.get("exit_reason", ""),
                    rec.get("strategy_mode", "실시간 당일 단타"),
                    int(rec["hold_minutes"]) if rec.get("hold_minutes") not in (None, "") else None,
                    float(rec["entry_rsi"]) if rec.get("entry_rsi") not in (None, "") else None,
                    float(rec["entry_vol_ratio"]) if rec.get("entry_vol_ratio") not in (None, "") else None,
                    float(rec["entry_open_gap_pct"]) if rec.get("entry_open_gap_pct") not in (None, "") else None,
                    float(rec["entry_val_krw"]) if rec.get("entry_val_krw") not in (None, "") else None,
                    float(rec["entry_score"]) if rec.get("entry_score") not in (None, "") else None,
                    float(rec.get("trading_cost", 0.0) or 0.0),
                    float(rec.get("commission", 0.0) or 0.0),
                    float(rec.get("tax", 0.0) or 0.0),
                    rec.get("notes", ""),
                    rec.get("created_at") or get_now_kst().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            restored += 1
        conn.commit()
    return restored


def _hydrate_trades_from_json_if_empty(db_path: str = DB_PATH, json_path: str = USER_TRADES_JSON_PATH) -> int:
    """
    Restores saved user trade records from durable JSON / GitHub data branch when
    starting on a fresh container (or when durable store has a newer `updated_at_ms`
    than the stale git-snapshot `app.db`).
    """
    global _HYDRATED_DEFAULT_DB, _CURRENT_TRADE_REV_MS
    is_default = _is_default_db(db_path)
    if is_default and _HYDRATED_DEFAULT_DB:
        return 0
    if not is_default and json_path == USER_TRADES_JSON_PATH:
        return 0

    try:
        local_rev, local_rows, local_exists = _read_local_trades_json(json_path)
        chosen_rev = local_rev
        chosen_rows = local_rows
        chosen_exists = local_exists
        from_remote = False

        if is_default:
            remote_res = _fetch_trades_from_github()
            if remote_res is not None:
                rem_rev, rem_rows = remote_res
                if rem_rev > chosen_rev or (not chosen_exists and rem_rows):
                    chosen_rev = rem_rev
                    chosen_rows = rem_rows
                    chosen_exists = True
                    from_remote = True

        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM trade_executions")
            existing_cnt = int(cursor.fetchone()[0])

        should_restore = False
        if chosen_exists:
            if existing_cnt == 0 and len(chosen_rows) > 0:
                should_restore = True
            elif chosen_rev > _CURRENT_TRADE_REV_MS and (from_remote or chosen_rev > 0):
                # Durable store has an explicit newer revision than the container's git snapshot
                should_restore = True

        restored = 0
        if should_restore:
            restored = _write_rows_into_sqlite(chosen_rows, db_path=db_path)
            if is_default:
                _CURRENT_TRADE_REV_MS = max(_CURRENT_TRADE_REV_MS, chosen_rev)
                if from_remote:
                    _write_local_trades_json(chosen_rows, _CURRENT_TRADE_REV_MS, json_path=json_path)
        elif is_default and local_rev > _CURRENT_TRADE_REV_MS:
            _CURRENT_TRADE_REV_MS = local_rev

        if is_default:
            _HYDRATED_DEFAULT_DB = True
        return restored
    except Exception:
        return 0


def _write_local_trades_json(
    rows: List[Dict[str, Any]],
    updated_at_ms: int,
    json_path: str = USER_TRADES_JSON_PATH,
) -> Dict[str, Any]:
    envelope = {
        "schema_version": 2,
        "updated_at_ms": int(updated_at_ms),
        "rows": rows,
    }
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(json_path),
            prefix="user_trades_",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            json.dump(envelope, tmp_f, ensure_ascii=False, indent=2)
            tmp_path = tmp_f.name
        os.replace(tmp_path, json_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return envelope


def _sync_trades_to_json(
    db_path: str = DB_PATH,
    json_path: str = USER_TRADES_JSON_PATH,
    bump_rev: bool = True,
    explicit_rev_ms: Optional[int] = None,
    sync_github: bool = True,
) -> int:
    """
    Atomically mirrors all rows in `trade_executions` to `data/user_trades.json`
    (with monotonic server `updated_at_ms`) and pushes to GitHub `user-data` branch
    when `GITHUB_TOKEN` is configured.
    """
    global _CURRENT_TRADE_REV_MS
    is_default = _is_default_db(db_path)
    if not is_default and json_path == USER_TRADES_JSON_PATH:
        return 0
    try:
        rows = _query_all_trade_rows_raw(db_path)
        now_ms = int(time.time() * 1000)
        if explicit_rev_ms is not None:
            next_rev = max(0, int(explicit_rev_ms))
        elif bump_rev:
            base_rev = _CURRENT_TRADE_REV_MS if is_default else 0
            next_rev = max(base_rev + 1, now_ms)
        else:
            next_rev = _CURRENT_TRADE_REV_MS if is_default else now_ms

        if is_default:
            _CURRENT_TRADE_REV_MS = next_rev

        envelope = _write_local_trades_json(rows, next_rev, json_path=json_path)
        if is_default and sync_github and is_github_trade_sync_configured():
            _push_trades_to_github(envelope)
        return next_rev
    except Exception:
        return _CURRENT_TRADE_REV_MS


def get_trade_journal_snapshot(db_path: str = DB_PATH) -> Dict[str, Any]:
    """
    Returns the current authoritative server snapshot of user trades (including
    `updated_at_ms` revision and sync status) for browser localStorage mirroring.
    """
    init_db(db_path)
    _hydrate_trades_from_json_if_empty(db_path)
    rows = _query_all_trade_rows_raw(db_path)
    rev_ms = _CURRENT_TRADE_REV_MS if _is_default_db(db_path) else 0
    return {
        "schema_version": 2,
        "updated_at_ms": int(rev_ms),
        "rows": rows,
        "github_sync_configured": is_github_trade_sync_configured(),
        "github_sync_status": _LAST_GITHUB_SYNC_STATUS,
    }


def replace_all_user_trades(
    records: List[Dict[str, Any]],
    updated_at_ms: Optional[int] = None,
    db_path: str = DB_PATH,
    sync_github: bool = True,
) -> int:
    """
    Replaces all user trades in SQLite with `records` (e.g. restored from browser
    auto-backup after a container redeploy or uploaded JSON backup) and persists
    the snapshot locally and to GitHub `user-data` if configured.
    """
    global _HYDRATED_DEFAULT_DB
    init_db(db_path)
    clean_records = [r for r in (records or []) if isinstance(r, dict) and r.get("entry_date") and r.get("code")]
    restored = _write_rows_into_sqlite(clean_records, db_path=db_path)
    if _is_default_db(db_path):
        _HYDRATED_DEFAULT_DB = True
    _sync_trades_to_json(
        db_path=db_path,
        bump_rev=(updated_at_ms is None),
        explicit_rev_ms=updated_at_ms,
        sync_github=sync_github,
    )
    return restored

TRADE_STRATEGY_OPTIONS = [
    "실시간 당일 단타",
    "스나이퍼 고확신",
    "주도주 종가배팅",
    "5% 급등 타겟",
    "장전 시초가 공략",
    "일반 퀀트 스코어링",
    "직접 판단/기타",
]

TRADE_EXIT_REASON_OPTIONS = [
    "익절",
    "분할익절",
    "손절",
    "종가청산",
    "보유중(미청산)",
    "기타청산",
]


def _normalize_hhmm(raw_time: Optional[str], default: str = "09:15") -> str:
    """Normalizes time input ('9:15', '0915', '09:15:00', datetime.time) into 'HH:MM'."""
    if raw_time is None:
        return default
    if hasattr(raw_time, "strftime"):
        return raw_time.strftime("%H:%M")
    txt = str(raw_time).strip()
    if not txt:
        return default
    digits = re.sub(r"[^0-9]", "", txt)
    if ":" in txt:
        parts = txt.split(":")
        try:
            hh = int(parts[0])
            mm = int(parts[1])
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return f"{hh:02d}:{mm:02d}"
        except (ValueError, IndexError):
            pass
    if len(digits) == 4:
        hh, mm = int(digits[:2]), int(digits[2:])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    if len(digits) == 3:
        hh, mm = int(digits[:1]), int(digits[1:])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}"
    return default


def _normalize_ymd(raw_date: Any, default: Optional[str] = None) -> str:
    if raw_date is None:
        return default or get_now_kst().strftime("%Y-%m-%d")
    if hasattr(raw_date, "strftime"):
        return raw_date.strftime("%Y-%m-%d")
    txt = str(raw_date).strip()
    if not txt:
        return default or get_now_kst().strftime("%Y-%m-%d")
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", txt)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    digits = re.sub(r"[^0-9]", "", txt)
    if len(digits) == 8:
        return f"{digits[:4]}-{digits[4:6]}-{digits[6:8]}"
    return default or get_now_kst().strftime("%Y-%m-%d")


def compute_hold_minutes(
    entry_date: str,
    entry_time: str,
    exit_date: Optional[str],
    exit_time: Optional[str],
) -> Optional[int]:
    """Calculates elapsed holding time in minutes between buy and sell timestamps."""
    if not exit_date:
        return None
    try:
        t0 = datetime.strptime(f"{entry_date} {_normalize_hhmm(entry_time, '09:00')}", "%Y-%m-%d %H:%M")
        t1 = datetime.strptime(f"{exit_date} {_normalize_hhmm(exit_time, '15:15')}", "%Y-%m-%d %H:%M")
        diff_min = int(round((t1 - t0).total_seconds() / 60.0))
        return max(0, diff_min)
    except Exception:
        return None


def classify_time_slot(entry_time: Optional[str]) -> str:
    """Groups HH:MM entry time into meaningful KRX intraday trading sessions."""
    hhmm = _normalize_hhmm(entry_time, "")
    if not hhmm:
        return "시각 미기록"
    try:
        hh, mm = [int(x) for x in hhmm.split(":")]
        hm = hh * 100 + mm
    except Exception:
        return "시각 미기록"
    if hm < 900:
        return "08:00~09:00 장전/동시호가"
    if hm < 930:
        return "09:00~09:30 장초반"
    if hm < 1030:
        return "09:30~10:30 골든타임"
    if hm < 1300:
        return "10:30~13:00 중반/점심"
    if hm < 1430:
        return "13:00~14:30 오후장"
    return "14:30~15:30 마감/종배"


def classify_hold_bucket(hold_minutes: Optional[int], entry_date: str, exit_date: Optional[str]) -> str:
    if hold_minutes is None:
        return "보유중"
    if exit_date and entry_date and exit_date > entry_date:
        return "오버나이트(익일+)"
    if hold_minutes < 15:
        return "초단타(15분 미만)"
    if hold_minutes < 60:
        return "단타(15~60분)"
    if hold_minutes < 180:
        return "장중(1~3시간)"
    return "당일종일(3시간+)"


def resolve_stock_for_journal(
    query_text: str,
    db_path: str = DB_PATH,
) -> Tuple[str, str]:
    """
    Resolves a user-typed stock name or 6-digit code against local universe/watchlist tables.
    Falls back cleanly to the raw text if not found in local tables.
    """
    raw = str(query_text or "").strip()
    if not raw:
        return "", ""

    # Support formats like "삼성전자 (005930)" or "005930 삼성전자"
    code_match = re.search(r"\b(\d{6})\b", raw)
    extracted_code = code_match.group(1) if code_match else ""
    cleaned_name = re.sub(r"[\(\[]?\d{6}[\)\]]?", "", raw).strip()

    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            if extracted_code:
                for tbl in ("universe", "watchlist"):
                    cursor.execute(f"SELECT code, name FROM {tbl} WHERE code = ? LIMIT 1", (extracted_code,))
                    row = cursor.fetchone()
                    if row:
                        return str(row["code"]), str(row["name"])
                return extracted_code, (cleaned_name or extracted_code)

            q_compact = re.sub(r"\s+", "", raw).lower()
            for tbl in ("watchlist", "universe"):
                cursor.execute(f"SELECT code, name FROM {tbl}")
                rows = cursor.fetchall()
                # 1) Exact match
                for r in rows:
                    nm = str(r["name"] or "")
                    if re.sub(r"\s+", "", nm).lower() == q_compact:
                        return str(r["code"]), nm
                # 2) Prefix / substring match (prefer shortest canonical name)
                candidates = []
                for r in rows:
                    nm = str(r["name"] or "")
                    nm_c = re.sub(r"\s+", "", nm).lower()
                    if nm_c.startswith(q_compact) or q_compact in nm_c:
                        candidates.append((len(nm_c), str(r["code"]), nm))
                if candidates:
                    candidates.sort(key=lambda x: x[0])
                    return candidates[0][1], candidates[0][2]
    except Exception:
        pass

    return (extracted_code or raw[:12]), (cleaned_name or raw)


def _enrich_trade_market_indicators(
    code: str,
    entry_date: str,
    entry_price: float,
) -> Dict[str, Optional[float]]:
    """
    Best-effort enrichment of a logged trade with Point-in-Time technical indicators
    from local OHLCV cache/fetcher. Never blocks or fails trade recording.
    """
    enriched: Dict[str, Optional[float]] = {
        "entry_rsi": None,
        "entry_vol_ratio": None,
        "entry_open_gap_pct": None,
        "entry_val_krw": None,
        "entry_score": None,
    }
    if not code or not re.fullmatch(r"\d{6}", str(code)):
        return enriched
    try:
        from src.collectors.market_data import fetch_ohlcv
        from src.core.scoring import compute_point_in_time_indicators, calculate_score_for_row

        df = fetch_ohlcv(code, start="2024-01-01", end=entry_date)
        if df is None or df.empty or len(df) < 20:
            return enriched

        df_pit = df.loc[:entry_date].copy()
        if df_pit.empty or len(df_pit) < 20:
            return enriched

        # Use T-1 bar for pre-entry score/indicators if entry_date is present, else latest bar
        if len(df_pit) >= 21 and df_pit.index[-1].strftime("%Y-%m-%d") == entry_date:
            t_bar = df_pit.iloc[-1]
            df_t1 = df_pit.iloc[:-1]
            prev_close = float(df_t1["Close"].iloc[-1])
            t_open = float(t_bar["Open"])
            if prev_close > 0 and t_open > 0:
                enriched["entry_open_gap_pct"] = round(((t_open - prev_close) / prev_close) * 100.0, 2)
        else:
            df_t1 = df_pit
            prev_close = float(df_t1["Close"].iloc[-1])
            if prev_close > 0 and entry_price > 0:
                enriched["entry_open_gap_pct"] = round(((entry_price - prev_close) / prev_close) * 100.0, 2)

        df_ind = compute_point_in_time_indicators(df_t1)
        if df_ind.empty:
            return enriched

        row = df_ind.iloc[-1]
        score_res = calculate_score_for_row(row)
        enriched["entry_score"] = round(float(score_res.get("score", 0.0)), 1)
        enriched["entry_rsi"] = round(float(score_res["breakdown"].get("rsi_val", 50.0)), 1)
        enriched["entry_vol_ratio"] = round(float(score_res["breakdown"].get("vol_ratio", 1.0)), 2)
        t1_close = float(row.get("Close", 0.0) or 0.0)
        vol_ma20 = float(row.get("VolMA20", 0.0) or 0.0)
        if t1_close > 0 and vol_ma20 > 0:
            enriched["entry_val_krw"] = round(t1_close * vol_ma20, 0)
    except Exception:
        pass
    return enriched


def _resolve_trade_costs(
    trading_cost: Optional[float],
    commission: Optional[float],
    tax: Optional[float],
) -> Tuple[float, float, float, float]:
    """
    Normalizes (매매비용, 수수료, 세금) and computes effective total cost without double-counting:
    - If `매매비용` is 0/blank while `수수료` or `세금` is given, `매매비용` auto-sums to `수수료 + 세금`.
    - If `수수료 + 세금` exceeds `매매비용`, `매매비용` and effective cost follow `수수료 + 세금`.
    - Otherwise effective total cost uses `매매비용` when > 0 (avoiding double counting when
      `매매비용` already represents `수수료 + 세금`).
    Returns `(trading_cost_val, commission_val, tax_val, effective_total_cost)`.
    """
    tc = max(0.0, float(trading_cost or 0.0))
    cm = max(0.0, float(commission or 0.0))
    tx = max(0.0, float(tax or 0.0))
    parts_sum = round(cm + tx, 2)
    if parts_sum > 0.0 and (tc <= 0.0 or parts_sum > tc):
        tc = parts_sum
    effective = tc if tc > 0.0 else parts_sum
    return round(tc, 2), round(cm, 2), round(tx, 2), round(effective, 2)


def record_user_trade(
    stock_query: str,
    entry_date: Any,
    entry_time: Any,
    entry_price: float,
    exit_date: Optional[Any] = None,
    exit_time: Optional[Any] = None,
    exit_price: Optional[float] = None,
    shares: int = 1,
    strategy_mode: Optional[str] = "실시간 당일 단타",
    exit_reason: Optional[str] = None,
    trading_cost: Optional[float] = 0.0,
    commission: Optional[float] = 0.0,
    tax: Optional[float] = 0.0,
    notes: str = "",
    enrich_indicators: bool = True,
    db_path: str = DB_PATH,
) -> Dict[str, Any]:
    """
    Saves a user's real trade execution into `trade_executions`.
    Computes return percentage (deducting user-entered trading_cost/commission/tax if any),
    PnL amount, and holding minutes.
    """
    init_db(db_path)

    entry_p = float(entry_price or 0.0)
    if entry_p <= 0:
        raise ValueError("매수가는 0보다 커야 합니다.")

    code, name = resolve_stock_for_journal(stock_query, db_path=db_path)
    if not code or not name:
        raise ValueError("종목명 또는 종목코드를 입력해 주세요.")

    e_date = _normalize_ymd(entry_date)
    e_time = _normalize_hhmm(entry_time, "09:15")
    qty = max(1, int(shares or 1))
    strat = str(strategy_mode or "실시간 당일 단타").strip() or "실시간 당일 단타"
    memo = str(notes or "").strip()
    tc_val, cm_val, tx_val, eff_cost = _resolve_trade_costs(trading_cost, commission, tax)

    has_exit_price = exit_price is not None and float(exit_price) > 0
    if not exit_reason or not str(exit_reason).strip():
        if not has_exit_price:
            reason = "보유중(미청산)"
        else:
            reason = "익절" if float(exit_price) >= entry_p else "손절"
    else:
        reason = str(exit_reason).strip()

    is_open_pos = (reason == "보유중(미청산)") or (not has_exit_price)
    if is_open_pos:
        x_date = None
        x_time = ""
        x_price = None
        hold_min = None
        net_ret_pct = None
        pnl_amt = None
    else:
        x_date = _normalize_ymd(exit_date, default=e_date)
        x_time = _normalize_hhmm(exit_time, "15:15")
        x_price = float(exit_price)
        hold_min = compute_hold_minutes(e_date, e_time, x_date, x_time)
        gross_pnl = (x_price - entry_p) * qty
        pnl_amt = round(gross_pnl - eff_cost, 0)
        invested = entry_p * qty
        net_ret_pct = round(((gross_pnl - eff_cost) / invested) * 100.0, 2) if invested > 0 else 0.0

    enriched = _enrich_trade_market_indicators(code, e_date, entry_p) if enrich_indicators else {
        "entry_rsi": None,
        "entry_vol_ratio": None,
        "entry_open_gap_pct": None,
        "entry_val_krw": None,
        "entry_score": None,
    }

    now_str = get_now_kst().strftime("%Y-%m-%d %H:%M:%S")
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO trade_executions (
                entry_date, entry_time, code, name, entry_price, shares,
                exit_date, exit_time, exit_price, pnl_amount, return_pct,
                exit_reason, strategy_mode, hold_minutes,
                entry_rsi, entry_vol_ratio, entry_open_gap_pct, entry_val_krw, entry_score,
                trading_cost, commission, tax,
                notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                e_date, e_time, code, name, entry_p, qty,
                x_date, x_time, x_price, pnl_amt, net_ret_pct,
                reason, strat, hold_min,
                enriched["entry_rsi"], enriched["entry_vol_ratio"],
                enriched["entry_open_gap_pct"], enriched["entry_val_krw"], enriched["entry_score"],
                tc_val, cm_val, tx_val,
                memo, now_str,
            ),
        )
        conn.commit()
        trade_id = int(cursor.lastrowid)

    _sync_trades_to_json(db_path)

    return {
        "id": trade_id,
        "entry_date": e_date,
        "entry_time": e_time,
        "code": code,
        "name": name,
        "entry_price": entry_p,
        "shares": qty,
        "exit_date": x_date,
        "exit_time": x_time,
        "exit_price": x_price,
        "pnl_amount": pnl_amt,
        "return_pct": net_ret_pct,
        "exit_reason": reason,
        "strategy_mode": strat,
        "hold_minutes": hold_min,
        "trading_cost": tc_val,
        "commission": cm_val,
        "tax": tx_val,
        "notes": memo,
        "created_at": now_str,
        **enriched,
    }


def list_user_trades(limit: int = 200, db_path: str = DB_PATH) -> pd.DataFrame:
    """Returns logged user trades ordered newest first."""
    init_db(db_path)
    _hydrate_trades_from_json_if_empty(db_path)
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, entry_date, COALESCE(entry_time, '') AS entry_time,
                       code, name, entry_price, shares,
                       exit_date, COALESCE(exit_time, '') AS exit_time,
                       exit_price, pnl_amount, return_pct,
                       COALESCE(exit_reason, '') AS exit_reason,
                       COALESCE(strategy_mode, '직접 판단/기타') AS strategy_mode,
                       hold_minutes, entry_rsi, entry_vol_ratio,
                       entry_open_gap_pct, entry_val_krw, entry_score,
                       COALESCE(trading_cost, 0) AS trading_cost,
                       COALESCE(commission, 0) AS commission,
                       COALESCE(tax, 0) AS tax,
                       COALESCE(notes, '') AS notes, created_at
                FROM trade_executions
                ORDER BY entry_date DESC, COALESCE(entry_time, '') DESC, id DESC
                LIMIT ?
                """,
                (int(limit),),
            )
            rows = [dict(r) for r in cursor.fetchall()]
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


def get_user_trade(trade_id: int, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a single user trade record by id."""
    init_db(db_path)
    _hydrate_trades_from_json_if_empty(db_path)
    try:
        with get_db_connection(db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, entry_date, COALESCE(entry_time, '') AS entry_time,
                       code, name, entry_price, shares,
                       exit_date, COALESCE(exit_time, '') AS exit_time,
                       exit_price, pnl_amount, return_pct,
                       COALESCE(exit_reason, '') AS exit_reason,
                       COALESCE(strategy_mode, '직접 판단/기타') AS strategy_mode,
                       hold_minutes, entry_rsi, entry_vol_ratio,
                       entry_open_gap_pct, entry_val_krw, entry_score,
                       COALESCE(trading_cost, 0) AS trading_cost,
                       COALESCE(commission, 0) AS commission,
                       COALESCE(tax, 0) AS tax,
                       COALESCE(notes, '') AS notes, created_at
                FROM trade_executions
                WHERE id = ?
                LIMIT 1
                """,
                (int(trade_id),),
            )
            row = cursor.fetchone()
            return dict(row) if row else None
    except Exception:
        return None


def update_user_trade(
    trade_id: int,
    stock_query: str,
    entry_date: Any,
    entry_time: Any,
    entry_price: float,
    exit_date: Optional[Any] = None,
    exit_time: Optional[Any] = None,
    exit_price: Optional[float] = None,
    shares: int = 1,
    strategy_mode: str = "실시간 당일 단타",
    exit_reason: Optional[str] = None,
    trading_cost: Optional[float] = None,
    commission: Optional[float] = None,
    tax: Optional[float] = None,
    notes: str = "",
    enrich_indicators: bool = True,
    db_path: str = DB_PATH,
) -> Optional[Dict[str, Any]]:
    """
    Updates an existing trade record in `trade_executions`, recalculating
    holding minutes, return %, PnL amount (accounting for user-entered costs), and indicators.
    """
    init_db(db_path)
    existing = get_user_trade(trade_id, db_path=db_path)
    if not existing:
        return None

    entry_p = float(entry_price or 0.0)
    if entry_p <= 0:
        raise ValueError("매수가는 0보다 커야 합니다.")

    code, name = resolve_stock_for_journal(stock_query, db_path=db_path)
    if not code or not name:
        raise ValueError("종목명 또는 종목코드를 입력해 주세요.")

    e_date = _normalize_ymd(entry_date)
    e_time = _normalize_hhmm(entry_time, "09:15")
    qty = max(1, int(shares or 1))
    strat = str(strategy_mode or "실시간 당일 단타").strip() or "실시간 당일 단타"
    memo = str(notes or "").strip()

    prev_tc = float(existing.get("trading_cost") or 0.0)
    prev_cm = float(existing.get("commission") or 0.0)
    prev_tx = float(existing.get("tax") or 0.0)
    tc_in = prev_tc if trading_cost is None else float(trading_cost or 0.0)
    cm_in = prev_cm if commission is None else float(commission or 0.0)
    tx_in = prev_tx if tax is None else float(tax or 0.0)
    # If user edited 수수료 or 세금 while leaving 매매비용 untouched at the old (수수료+세금) sum,
    # automatically re-sync 매매비용 to the new (수수료+세금) sum.
    if (
        abs(tc_in - prev_tc) < 1e-6
        and abs(prev_tc - (prev_cm + prev_tx)) < 1e-6
        and (abs(cm_in - prev_cm) >= 1e-6 or abs(tx_in - prev_tx) >= 1e-6)
    ):
        tc_in = round(cm_in + tx_in, 2)
    tc_val, cm_val, tx_val, eff_cost = _resolve_trade_costs(tc_in, cm_in, tx_in)

    has_exit_price = exit_price is not None and float(exit_price) > 0
    if not exit_reason or not str(exit_reason).strip():
        if not has_exit_price:
            reason = "보유중(미청산)"
        else:
            reason = "익절" if float(exit_price) >= entry_p else "손절"
    else:
        reason = str(exit_reason).strip()

    is_open_pos = (reason == "보유중(미청산)") or (not has_exit_price)
    if is_open_pos:
        x_date = None
        x_time = ""
        x_price = None
        hold_min = None
        net_ret_pct = None
        pnl_amt = None
    else:
        x_date = _normalize_ymd(exit_date, default=e_date)
        x_time = _normalize_hhmm(exit_time, "15:15")
        x_price = float(exit_price)
        hold_min = compute_hold_minutes(e_date, e_time, x_date, x_time)
        gross_pnl = (x_price - entry_p) * qty
        pnl_amt = round(gross_pnl - eff_cost, 0)
        invested = entry_p * qty
        net_ret_pct = round(((gross_pnl - eff_cost) / invested) * 100.0, 2) if invested > 0 else 0.0

    if enrich_indicators and (code != existing.get("code") or e_date != existing.get("entry_date") or existing.get("entry_rsi") is None):
        enriched = _enrich_trade_market_indicators(code, e_date, entry_p)
    else:
        enriched = {
            "entry_rsi": existing.get("entry_rsi"),
            "entry_vol_ratio": existing.get("entry_vol_ratio"),
            "entry_open_gap_pct": existing.get("entry_open_gap_pct"),
            "entry_val_krw": existing.get("entry_val_krw"),
            "entry_score": existing.get("entry_score"),
        }

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            UPDATE trade_executions SET
                entry_date = ?, entry_time = ?, code = ?, name = ?,
                entry_price = ?, shares = ?,
                exit_date = ?, exit_time = ?, exit_price = ?,
                pnl_amount = ?, return_pct = ?, exit_reason = ?,
                strategy_mode = ?, hold_minutes = ?,
                entry_rsi = ?, entry_vol_ratio = ?, entry_open_gap_pct = ?,
                entry_val_krw = ?, entry_score = ?,
                trading_cost = ?, commission = ?, tax = ?, notes = ?
            WHERE id = ?
            """,
            (
                e_date, e_time, code, name,
                entry_p, qty,
                x_date, x_time, x_price,
                pnl_amt, net_ret_pct, reason,
                strat, hold_min,
                enriched["entry_rsi"], enriched["entry_vol_ratio"], enriched["entry_open_gap_pct"],
                enriched["entry_val_krw"], enriched["entry_score"],
                tc_val, cm_val, tx_val, memo,
                int(trade_id),
            ),
        )
        conn.commit()
        if cursor.rowcount <= 0:
            return None

    _sync_trades_to_json(db_path)

    return {
        "id": int(trade_id),
        "entry_date": e_date,
        "entry_time": e_time,
        "code": code,
        "name": name,
        "entry_price": entry_p,
        "shares": qty,
        "exit_date": x_date,
        "exit_time": x_time,
        "exit_price": x_price,
        "pnl_amount": pnl_amt,
        "return_pct": net_ret_pct,
        "exit_reason": reason,
        "strategy_mode": strat,
        "hold_minutes": hold_min,
        "trading_cost": tc_val,
        "commission": cm_val,
        "tax": tx_val,
        "notes": memo,
        "created_at": existing.get("created_at"),
        **enriched,
    }


def delete_user_trade(trade_id: int, db_path: str = DB_PATH) -> bool:
    """Deletes a trade record by id."""
    init_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM trade_executions WHERE id = ?", (int(trade_id),))
        conn.commit()
        deleted = cursor.rowcount > 0
    if deleted:
        _sync_trades_to_json(db_path)
    return deleted


def delete_user_trades_batch(trade_ids: List[int], db_path: str = DB_PATH) -> int:
    """Deletes multiple trade records in a single transaction."""
    clean_ids = [int(x) for x in (trade_ids or []) if x is not None]
    if not clean_ids:
        return 0
    init_db(db_path)
    placeholders = ",".join(["?"] * len(clean_ids))
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(f"DELETE FROM trade_executions WHERE id IN ({placeholders})", clean_ids)
        conn.commit()
        deleted_cnt = int(cursor.rowcount)
    if deleted_cnt > 0:
        _sync_trades_to_json(db_path)
    return deleted_cnt


def _parse_datetime_cell(raw_val: Any, default_date: str, default_time: str) -> Tuple[Optional[str], Optional[str]]:
    """Parses an inline table cell like '2026-12-22 09:15' into (YYYY-MM-DD, HH:MM)."""
    if raw_val is None or (isinstance(raw_val, float) and np.isnan(raw_val)):
        return None, None
    txt = str(raw_val).strip()
    if not txt or txt in ("-", "보유중", "None", "nan"):
        return None, None
    parts = txt.split()
    d_part = _normalize_ymd(parts[0], default=default_date)
    t_part = _normalize_hhmm(parts[1], default=default_time) if len(parts) >= 2 else default_time
    return d_part, t_part


def _parse_number_cell(raw_val: Any) -> Optional[float]:
    """Parses numeric table cell values (int, float, comma-formatted string, empty/dash)."""
    if raw_val is None:
        return None
    if isinstance(raw_val, (int, float, np.number)):
        if np.isnan(float(raw_val)):
            return None
        return float(raw_val)
    txt = str(raw_val).strip().replace(",", "")
    if not txt or txt in ("-", "None", "nan"):
        return None
    try:
        return float(txt)
    except ValueError:
        return None


def _cell_norm_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return ""
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return str(int(round(fval))) if abs(fval - round(fval)) < 1e-6 else f"{fval:.4f}"
    return str(val).strip()


def _parse_combined_datetime_cell(raw_val: Any, default_date: str) -> Tuple[str, str, Optional[str], Optional[str]]:
    """
    Parses a 2-line combined `일시` cell such as:
        매수 2026-12-22 09:15
        매도 2026-12-22 10:10
    into (entry_date, entry_time, exit_date, exit_time).
    """
    txt = str(raw_val or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    buy_line = ""
    sell_line = ""
    for ln in lines:
        if ln.startswith("매수"):
            buy_line = re.sub(r"^매수[:\s]*", "", ln).strip()
        elif ln.startswith("매도"):
            sell_line = re.sub(r"^매도[:\s]*", "", ln).strip()
        elif not buy_line:
            buy_line = ln
        elif not sell_line:
            sell_line = ln

    e_date, e_time = _parse_datetime_cell(buy_line, default_date=default_date, default_time="09:15")
    e_date = e_date or default_date
    e_time = e_time or "09:15"
    x_date, x_time = _parse_datetime_cell(sell_line, default_date=e_date, default_time="15:15")
    return e_date, e_time, x_date, x_time


def apply_inline_trade_edits(
    orig_df: pd.DataFrame,
    edited_df: pd.DataFrame,
    row_ids: List[int],
    enrich_indicators: bool = True,
    db_path: str = DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Compares `edited_df` from st.data_editor against `orig_df`, updates every modified
    row in `trade_executions` (recalculating return_pct, pnl_amount, hold_minutes),
    and returns the list of updated trade dicts.
    Supports both combined 2-line `일시` and separate `매수일시`/`매도일시` columns.
    """
    if orig_df is None or edited_df is None or orig_df.empty or edited_df.empty:
        return []

    check_cols = ["일시", "매수일시", "종목명", "코드", "전략", "매수가", "수량", "매도일시", "매도가", "매매비용", "수수료", "세금", "구분", "메모"]
    updated_records: List[Dict[str, Any]] = []
    n_rows = min(len(orig_df), len(edited_df), len(row_ids))
    today_default = get_now_kst().strftime("%Y-%m-%d")

    for i in range(n_rows):
        orig_row = orig_df.iloc[i]
        new_row = edited_df.iloc[i]

        changed = False
        for col in check_cols:
            if col in orig_df.columns and col in edited_df.columns:
                if _cell_norm_str(orig_row[col]) != _cell_norm_str(new_row[col]):
                    changed = True
                    break
        if not changed:
            continue

        tid = int(row_ids[i])
        orig_name = _cell_norm_str(orig_row.get("종목명"))
        new_name = _cell_norm_str(new_row.get("종목명"))
        orig_code = _cell_norm_str(orig_row.get("코드"))
        new_code = _cell_norm_str(new_row.get("코드"))

        if new_name and new_name != orig_name:
            stock_q = new_name
        elif new_code and new_code != orig_code:
            stock_q = new_code
        else:
            stock_q = f"{new_name} ({new_code})" if (new_name and new_code) else (new_name or new_code)

        if "일시" in edited_df.columns:
            e_date, e_time, x_date, x_time = _parse_combined_datetime_cell(
                new_row.get("일시"), default_date=today_default
            )
        else:
            e_date, e_time = _parse_datetime_cell(
                new_row.get("매수일시"), default_date=today_default, default_time="09:15"
            )
            e_date = e_date or today_default
            e_time = e_time or "09:15"
            x_date, x_time = _parse_datetime_cell(
                new_row.get("매도일시"), default_date=e_date, default_time="15:15"
            )

        e_price = _parse_number_cell(new_row.get("매수가"))
        if e_price is None or e_price <= 0:
            raise ValueError(f"No.{i + 1} 행의 매수가는 0보다 커야 합니다.")

        shares_num = _parse_number_cell(new_row.get("수량"))
        shares_int = max(1, int(round(shares_num))) if shares_num is not None else 1

        new_reason = _cell_norm_str(new_row.get("구분")) or None
        x_price = _parse_number_cell(new_row.get("매도가"))
        if new_reason == "보유중(미청산)" or x_price is None or x_price <= 0:
            x_date, x_time, x_price = None, None, None
        else:
            x_date = x_date or e_date
            x_time = x_time or "15:15"

        new_strat = _cell_norm_str(new_row.get("전략")) or "실시간 당일 단타"
        new_notes = _cell_norm_str(new_row.get("메모"))
        new_tc = _parse_number_cell(new_row.get("매매비용")) if "매매비용" in edited_df.columns else None
        new_cm = _parse_number_cell(new_row.get("수수료")) if "수수료" in edited_df.columns else None
        new_tx = _parse_number_cell(new_row.get("세금")) if "세금" in edited_df.columns else None

        res = update_user_trade(
            trade_id=tid,
            stock_query=stock_q,
            entry_date=e_date,
            entry_time=e_time,
            entry_price=e_price,
            exit_date=x_date,
            exit_time=x_time,
            exit_price=x_price,
            shares=shares_int,
            strategy_mode=new_strat,
            exit_reason=new_reason,
            trading_cost=new_tc,
            commission=new_cm,
            tax=new_tx,
            notes=new_notes,
            enrich_indicators=enrich_indicators,
            db_path=db_path,
        )
        if res:
            updated_records.append(res)

    return updated_records


def analyze_user_trade_feedback(db_path: str = DB_PATH) -> Dict[str, Any]:
    """
    Analyzes settled user trade logs to quantify:
    - Overall realized win rate, average net return, avg win/loss, avg holding time
    - Time-of-day (매수 시간대별) win rate and net return
    - Strategy-mode (전략별) win rate and net return
    - Holding-duration (보유시간별) win rate and net return
    - Data-backed parameter feedback adjustments consumed by the AI optimizer
    """
    df_all = list_user_trades(limit=500, db_path=db_path)
    if df_all.empty:
        return {
            "total_logged": 0,
            "total_trades": 0,
            "open_trades": 0,
            "hits": 0,
            "win_rate": 0.0,
            "avg_return_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "avg_hold_minutes": 0.0,
            "optimizer_weight": 0.0,
            "optimizer_active": False,
            "time_slot_summary": pd.DataFrame(),
            "strategy_summary": pd.DataFrame(),
            "hold_summary": pd.DataFrame(),
            "insights": ["아직 등록된 실매매 기록이 없습니다. 매수·매도 내역을 입력하면 시간대·보유시간·전략별 성과가 자동 분석되고 최적화에 반영됩니다."],
            "feedback_adjustments": {},
            "enriched_trades_df": pd.DataFrame(),
        }

    settled = df_all[df_all["return_pct"].notna()].copy()
    open_cnt = int(len(df_all) - len(settled))
    total_settled = int(len(settled))

    if total_settled == 0:
        return {
            "total_logged": int(len(df_all)),
            "total_trades": 0,
            "open_trades": open_cnt,
            "hits": 0,
            "win_rate": 0.0,
            "avg_return_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "avg_hold_minutes": 0.0,
            "optimizer_weight": 0.0,
            "optimizer_active": False,
            "time_slot_summary": pd.DataFrame(),
            "strategy_summary": pd.DataFrame(),
            "hold_summary": pd.DataFrame(),
            "insights": [f"보유중(미청산) 종목 {open_cnt}건이 기록되어 있습니다. 매도 내역이 추가되면 실매매 성과 분석과 최적화 반영이 시작됩니다."],
            "feedback_adjustments": {},
            "enriched_trades_df": pd.DataFrame(),
        }

    settled["return_pct"] = pd.to_numeric(settled["return_pct"], errors="coerce").fillna(0.0)
    settled["is_hit"] = settled["return_pct"] > 0
    settled["time_slot"] = settled["entry_time"].apply(classify_time_slot)
    settled["hold_bucket"] = [
        classify_hold_bucket(
            int(hm) if pd.notna(hm) else None,
            str(ed),
            str(xd) if pd.notna(xd) else None,
        )
        for hm, ed, xd in zip(settled["hold_minutes"], settled["entry_date"], settled["exit_date"])
    ]

    hits = int(settled["is_hit"].sum())
    win_rate = round((hits / total_settled) * 100.0, 1)
    avg_ret = round(float(settled["return_pct"].mean()), 2)
    wins_s = settled.loc[settled["is_hit"], "return_pct"]
    losses_s = settled.loc[~settled["is_hit"], "return_pct"]
    avg_win = round(float(wins_s.mean()), 2) if not wins_s.empty else 0.0
    avg_loss = round(float(losses_s.mean()), 2) if not losses_s.empty else 0.0
    valid_holds = pd.to_numeric(settled["hold_minutes"], errors="coerce").dropna()
    avg_hold_min = round(float(valid_holds.mean()), 1) if not valid_holds.empty else 0.0

    def _agg_table(group_col: str, label_col: str) -> pd.DataFrame:
        grp = settled.groupby(group_col, dropna=False).agg(
            거래수=("return_pct", "count"),
            적중수=("is_hit", "sum"),
            평균수익률=("return_pct", "mean"),
        ).reset_index()
        grp["승률(%)"] = (grp["적중수"] / grp["거래수"] * 100.0).round(1)
        grp["평균수익률(%)"] = grp["평균수익률"].round(2)
        grp = grp.rename(columns={group_col: label_col})
        return grp[[label_col, "거래수", "적중수", "승률(%)", "평균수익률(%)"]].sort_values(
            by=["평균수익률(%)", "승률(%)"], ascending=False
        ).reset_index(drop=True)

    time_slot_df = _agg_table("time_slot", "매수 시간대")
    strat_df = _agg_table("strategy_mode", "전략 구분")
    hold_df = _agg_table("hold_bucket", "보유 시간")

    # Optimizer blending weight: ramps smoothly from 0 (for < 5 trades) up to 0.50 (at 20+ trades)
    optimizer_active = total_settled >= 5
    optimizer_weight = round(min(0.50, total_settled / 40.0), 2) if optimizer_active else 0.0

    insights: List[str] = []
    adjustments: Dict[str, Any] = {}

    # 1) Time-of-day alpha / weak slot detection
    valid_slots = time_slot_df[(time_slot_df["매수 시간대"] != "시각 미기록") & (time_slot_df["거래수"] >= 2)]
    if not valid_slots.empty:
        best_slot = valid_slots.iloc[0]
        worst_slot = valid_slots.iloc[-1]
        if best_slot["평균수익률(%)"] > 0:
            adjustments["preferred_time_slot"] = str(best_slot["매수 시간대"])
            insights.append(
                f"최우수 진입 시간대는 [{best_slot['매수 시간대']}] (승률 {best_slot['승률(%)']:.1f}%, 평균 {best_slot['평균수익률(%)']:+.2f}%, {int(best_slot['거래수'])}건)입니다."
            )
        if len(valid_slots) >= 2 and worst_slot["평균수익률(%)"] < -0.5 and worst_slot["승률(%)"] < 45.0:
            adjustments["avoid_time_slot"] = str(worst_slot["매수 시간대"])
            insights.append(
                f"[{worst_slot['매수 시간대']}] 진입은 승률 {worst_slot['승률(%)']:.1f}% · 평균 {worst_slot['평균수익률(%)']:+.2f}%로 부진하여 진입 필터 강화/회피가 권장됩니다."
            )
            if "09:00~09:30" in str(worst_slot["매수 시간대"]):
                adjustments["max_gap_delta"] = -0.3

    # 2) Realized win/loss ratio -> TP/SL calibration
    if not wins_s.empty and len(wins_s) >= 3:
        p65_win = float(np.percentile(wins_s, 65))
        rec_tp = round(min(5.0, max(2.0, p65_win)), 1)
        adjustments["recommended_tp_pct"] = rec_tp
    if not losses_s.empty and len(losses_s) >= 3:
        median_loss = abs(float(np.median(losses_s)))
        if median_loss >= 2.8:
            adjustments["recommended_sl_pct"] = 2.0
            insights.append(
                f"실매매 평균 손실폭({avg_loss:.2f}%)이 커 손절 지연 경향이 보입니다. -2.0% 기계적 손절선 준수가 수익률 방어의 핵심입니다."
            )
        else:
            adjustments["recommended_sl_pct"] = round(min(2.5, max(1.5, median_loss)), 1)

    # 3) Overall defensive tightening when user's recent real win rate is below 50%
    if optimizer_active and (win_rate < 50.0 or avg_ret < 0.0):
        adjustments["score_delta"] = 2.0 if win_rate < 45.0 else 1.0
        adjustments["vol_min_delta"] = 0.1
        insights.append(
            f"실매매 누적 승률 {win_rate:.1f}%({avg_ret:+.2f}%) 피드백을 반영해 최적화 시 최소 스코어(+{adjustments['score_delta']:.0f}점) 및 거래량 기준(+0.1배)을 보수적으로 상향 보정합니다."
        )
    elif optimizer_active:
        insights.append(
            f"실매매 누적 {total_settled}건(승률 {win_rate:.1f}%, 평균 {avg_ret:+.2f}%)이 AI 최적화에 {int(optimizer_weight * 100)}% 가중치로 자동 반영 중입니다."
        )
    else:
        insights.append(
            f"현재 청산 완료 {total_settled}건 기록됨 (5건 이상 누적 시 08:59 자동 최적화 파라미터에 실매매 가중치가 자동 반영됩니다)."
        )

    # 4) Build verifier-compatible enriched DataFrame for direct blending into grid search
    enriched_mask = (
        settled["entry_rsi"].notna()
        & settled["entry_vol_ratio"].notna()
        & settled["entry_val_krw"].notna()
        & settled["entry_score"].notna()
    )
    enriched_sub = settled[enriched_mask].copy()
    if not enriched_sub.empty:
        enriched_trades_df = pd.DataFrame({
            "pred_date": enriched_sub["entry_date"].astype(str),
            "exec_date": enriched_sub["exit_date"].fillna(enriched_sub["entry_date"]).astype(str),
            "strategy_mode": enriched_sub["strategy_mode"].astype(str),
            "code": enriched_sub["code"].astype(str),
            "t1_score": pd.to_numeric(enriched_sub["entry_score"], errors="coerce").fillna(70.0),
            "t1_val_krw": pd.to_numeric(enriched_sub["entry_val_krw"], errors="coerce").fillna(15_000_000_000.0),
            "rsi": pd.to_numeric(enriched_sub["entry_rsi"], errors="coerce").fillna(60.0),
            "vol_ratio": pd.to_numeric(enriched_sub["entry_vol_ratio"], errors="coerce").fillna(1.2),
            "open_gap_pct": pd.to_numeric(enriched_sub["entry_open_gap_pct"], errors="coerce").fillna(0.5),
            "max_gain_pct": pd.to_numeric(enriched_sub["return_pct"], errors="coerce").fillna(0.0),
            "close_gain_pct": pd.to_numeric(enriched_sub["return_pct"], errors="coerce").fillna(0.0),
            "net_return_pct": pd.to_numeric(enriched_sub["return_pct"], errors="coerce").fillna(0.0),
            "is_hit": enriched_sub["is_hit"].astype(bool),
        })
    else:
        enriched_trades_df = pd.DataFrame()

    return {
        "total_logged": int(len(df_all)),
        "total_trades": total_settled,
        "open_trades": open_cnt,
        "hits": hits,
        "win_rate": win_rate,
        "avg_return_pct": avg_ret,
        "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss,
        "avg_hold_minutes": avg_hold_min,
        "optimizer_weight": optimizer_weight,
        "optimizer_active": optimizer_active,
        "time_slot_summary": time_slot_df,
        "strategy_summary": strat_df,
        "hold_summary": hold_df,
        "insights": insights,
        "feedback_adjustments": adjustments,
        "enriched_trades_df": enriched_trades_df,
    }

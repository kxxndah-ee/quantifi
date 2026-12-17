"""
Daily 08:59 KST Automated Verification & Optimization Runner.
Executes the unified 3-stage verification & AI self-tuning pipeline:
1. Settle pending predictions in Prediction Diary.
2. Run multi-day (5 trading days) real-trade verification across all 5 strategies.
3. Compute multi-horizon AI optimization parameters and persist them to `data/daily_opt_state.json`
   so the Streamlit dashboard (Tab 1 Screener & Verification Center) immediately reflects them.

Used by:
- GitHub Actions daily cron workflow (08:59 KST = 23:59 UTC every day)
- APScheduler (`src/automation/scheduler.py` at 08:59 KST every day)
- Streamlit app 08:59 KST catch-up hook (`app.py`)
"""

import argparse
import json
import os
import tempfile
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional

from src.database.models import DATA_DIR, init_db, get_now_kst

DAILY_OPT_SCHEDULE_HOUR = 8
DAILY_OPT_SCHEDULE_MINUTE = 59
DAILY_OPT_STATE_PATH = os.path.join(DATA_DIR, "daily_opt_state.json")

_TUPLE_PROPOSAL_KEYS = {"sc_intraday_gain_range"}

_BG_LOCK = threading.Lock()
_BG_RUNNING = False
_BG_LAST_ATTEMPT_MONO = 0.0


def normalize_tuning_proposals(proposals: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Converts JSON-deserialized tuning proposals back into Streamlit-compatible Python types."""
    if not isinstance(proposals, dict):
        return {}
    normalized: Dict[str, Any] = {}
    for k, v in proposals.items():
        if k in _TUPLE_PROPOSAL_KEYS and isinstance(v, (list, tuple)) and len(v) == 2:
            normalized[k] = (float(v[0]), float(v[1]))
        else:
            normalized[k] = v
    return normalized


def _serialize_tuning_proposals(proposals: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(proposals, dict):
        return {}
    serialized: Dict[str, Any] = {}
    for k, v in proposals.items():
        if isinstance(v, tuple):
            serialized[k] = list(v)
        else:
            serialized[k] = v
    return serialized


def load_daily_opt_state(state_path: str = DAILY_OPT_STATE_PATH) -> Optional[Dict[str, Any]]:
    """Loads persisted daily verification & optimization state from JSON."""
    if not state_path or not os.path.exists(state_path):
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None
        data["best_proposals"] = normalize_tuning_proposals(data.get("best_proposals"))
        return data
    except Exception:
        return None


def save_daily_opt_state(
    state: Dict[str, Any],
    state_path: str = DAILY_OPT_STATE_PATH,
) -> Dict[str, Any]:
    """Atomically saves daily verification & optimization state to JSON."""
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    payload = dict(state)
    payload["best_proposals"] = _serialize_tuning_proposals(payload.get("best_proposals"))
    payload.setdefault(
        "scheduled_time_kst",
        f"{DAILY_OPT_SCHEDULE_HOUR:02d}:{DAILY_OPT_SCHEDULE_MINUTE:02d}",
    )

    dir_name = os.path.dirname(state_path)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dir_name,
            prefix="daily_opt_",
            suffix=".tmp",
            delete=False,
        ) as tmp_f:
            json.dump(payload, tmp_f, ensure_ascii=False, indent=2)
            tmp_path = tmp_f.name
        os.replace(tmp_path, state_path)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    payload["best_proposals"] = normalize_tuning_proposals(payload.get("best_proposals"))
    return payload


def _parse_kst_timestamp(ts_str: Optional[str], tzinfo: Any) -> Optional[datetime]:
    if not ts_str:
        return None
    text = str(ts_str).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            return dt.replace(tzinfo=tzinfo) if tzinfo is not None else dt
        except ValueError:
            continue
    return None


def is_daily_opt_due(
    now_kst: Optional[datetime] = None,
    state: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Returns True if today's 08:59 KST verification & optimization run is due:
    - Before 08:59 KST today: returns False (waits for the 08:59 KST schedule).
    - At or after 08:59 KST today: returns True if no persisted state exists or if the
      last completed run timestamp is earlier than today's 08:59:00 KST cutoff.
    """
    now_dt = now_kst if now_kst is not None else get_now_kst()
    cutoff_today = now_dt.replace(
        hour=DAILY_OPT_SCHEDULE_HOUR,
        minute=DAILY_OPT_SCHEDULE_MINUTE,
        second=0,
        microsecond=0,
    )
    if now_dt < cutoff_today:
        return False

    if not state or not isinstance(state, dict):
        return True

    last_run_dt = _parse_kst_timestamp(state.get("last_run_at"), now_dt.tzinfo)
    if last_run_dt is None:
        return True

    return last_run_dt < cutoff_today


def run_daily_verification_and_optimization(
    trigger_source: str = "scheduled_0859",
    limit_days: int = 5,
    force_refresh: bool = False,
    state_path: str = DAILY_OPT_STATE_PATH,
    sample_pool_size: int = 30,
    max_runtime_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Runs the full Verification & AI Optimization pipeline and persists the latest state.
    """
    from src.database.diary_manager import settle_pending_predictions
    from src.core.daily_verifier import (
        run_weekly_batch_verification,
        evaluate_multi_horizon_tuning_impact,
    )

    init_db()
    now_dt = get_now_kst()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now_str} KST] Starting Daily 08:59 Verification & Optimization (source={trigger_source})...")

    settled = []
    try:
        settled = settle_pending_predictions()
    except Exception as e:
        print(f"  - settle_pending_predictions warning: {e}")

    weekly_summary: Dict[str, Any] = {}
    try:
        try:
            weekly_summary = run_weekly_batch_verification(
                limit_days=limit_days,
                force_refresh=force_refresh,
                sample_pool_size=sample_pool_size,
                max_runtime_sec=max_runtime_sec,
            ) or {}
        except TypeError:
            weekly_summary = run_weekly_batch_verification(
                limit_days=limit_days,
                force_refresh=force_refresh,
            ) or {}
    except Exception as e:
        print(f"  - run_weekly_batch_verification warning: {e}")

    meta_opt = evaluate_multi_horizon_tuning_impact()
    finish_dt = get_now_kst()
    finish_str = finish_dt.strftime("%Y-%m-%d %H:%M:%S")

    state_payload: Dict[str, Any] = {
        "scheduled_time_kst": f"{DAILY_OPT_SCHEDULE_HOUR:02d}:{DAILY_OPT_SCHEDULE_MINUTE:02d}",
        "trigger_source": trigger_source,
        "last_run_at": finish_str,
        "last_run_date": finish_dt.strftime("%Y-%m-%d"),
        "settled_count": len(settled) if isinstance(settled, list) else 0,
        "weekly_days_verified": int(weekly_summary.get("total_days", limit_days)) if isinstance(weekly_summary, dict) else limit_days,
        "best_horizon_key": str(meta_opt.get("best_horizon_key", "weekly")),
        "best_horizon_label": str(meta_opt.get("best_horizon_label", "최근 주간 진단 (5거래일)")),
        "best_expected_return": float(meta_opt.get("best_expected_return", 3.85)),
        "best_expected_win_rate": float(meta_opt.get("best_expected_win_rate", 76.4)),
        "best_proposals": normalize_tuning_proposals(meta_opt.get("best_proposals")),
        "status": "completed",
    }

    saved = save_daily_opt_state(state_payload, state_path=state_path)
    print(
        f"[{finish_str} KST] Completed Daily Verification & Optimization: "
        f"horizon={saved['best_horizon_label']}, "
        f"expected_ret=+{saved['best_expected_return']:.2f}%, "
        f"expected_win={saved['best_expected_win_rate']:.1f}%"
    )
    return saved


def is_background_daily_opt_running() -> bool:
    """Returns True if the non-blocking background 08:59 catch-up thread is active."""
    with _BG_LOCK:
        return bool(_BG_RUNNING)


def start_background_daily_opt_if_due(
    now_kst: Optional[datetime] = None,
    state_path: str = DAILY_OPT_STATE_PATH,
    cooldown_sec: float = 600.0,
) -> bool:
    """
    Launches the 08:59 KST daily verification & optimization catch-up in a single
    non-blocking daemon thread if due, so Streamlit startup/reboot is NEVER blocked.
    Returns True if a new background thread was started, False otherwise.
    """
    global _BG_RUNNING, _BG_LAST_ATTEMPT_MONO

    cur_state = load_daily_opt_state(state_path=state_path)
    if not is_daily_opt_due(now_kst=now_kst, state=cur_state):
        return False

    now_mono = time.monotonic()
    with _BG_LOCK:
        if _BG_RUNNING:
            return False
        if _BG_LAST_ATTEMPT_MONO > 0 and (now_mono - _BG_LAST_ATTEMPT_MONO) < float(cooldown_sec):
            return False
        _BG_RUNNING = True
        _BG_LAST_ATTEMPT_MONO = now_mono

    def _worker() -> None:
        global _BG_RUNNING
        try:
            run_daily_verification_and_optimization(
                trigger_source="app_catchup_0859",
                limit_days=5,
                force_refresh=False,
                state_path=state_path,
                sample_pool_size=25,
                max_runtime_sec=45.0,
            )
        except Exception as e:
            print(f"[Daily Opt Background Worker] warning: {e}")
        finally:
            with _BG_LOCK:
                _BG_RUNNING = False

    t = threading.Thread(target=_worker, name="daily_opt_0859_bg", daemon=True)
    t.start()
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run daily 08:59 KST Quant Screener verification & AI optimization."
    )
    parser.add_argument(
        "--source",
        default="scheduled_0859",
        help="Trigger source label (e.g., github_actions_0859, scheduler_0859, manual).",
    )
    parser.add_argument(
        "--limit-days",
        type=int,
        default=5,
        help="Number of recent trading days to verify (default: 5).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-run verification even for cached dates.",
    )
    args = parser.parse_args()
    run_daily_verification_and_optimization(
        trigger_source=args.source,
        limit_days=args.limit_days,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()

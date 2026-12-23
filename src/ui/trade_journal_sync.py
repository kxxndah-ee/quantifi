"""
Automatic Browser localStorage Sync Bridge for Real Trade Journal (Streamlit Components v2).
Protects user-logged trades against Streamlit Cloud ephemeral container resets/redeploys:
- Mirrors every server save/edit/delete (identified by monotonic server `updated_at_ms`)
  into the browser's `window.localStorage` (`quantifi_user_trades_v2`).
- When the Streamlit Cloud container restarts and rolls back to the older git snapshot,
  automatically detects `local.updated_at_ms > server.updated_at_ms` and pushes the
  preserved trades back to the server once per server boot.
"""

from typing import Any, Dict, List, Optional, Tuple
import hashlib
import json
import streamlit as st

_TJ_SYNC_HTML = '<div id="tj-sync-root"></div>'

_TJ_SYNC_CSS = """
#tj-sync-root {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: hidden !important;
}
"""

_TJ_SYNC_JS = r"""
export default function(component) {
    const { data, setTriggerValue } = component;
    const STORAGE_KEY = "quantifi_user_trades_v2";
    const BACKUP_KEY = "quantifi_user_trades_backup_v2";

    try {
        const bootId = String((data && data.boot_id) || "");
        const serverRev = Number((data && data.updated_at_ms) || 0);
        const serverRows = Array.isArray(data && data.rows) ? data.rows : [];
        const serverSig = String((data && data.sig) || "");

        let localObj = null;
        try {
            const raw = window.localStorage.getItem(STORAGE_KEY);
            if (raw) {
                const parsed = JSON.parse(raw);
                if (parsed && typeof parsed === "object" && Array.isArray(parsed.rows)) {
                    localObj = parsed;
                }
            }
        } catch (e) {
            localObj = null;
        }

        const localRev = localObj ? Number(localObj.updated_at_ms || 0) : -1;
        const localSig = localObj ? String(localObj.sig || "") : "";

        // Case 1: Browser localStorage has a strictly newer server-minted revision
        // (e.g. Streamlit Cloud redeployed / rebooted and reset SQLite to git snapshot).
        if (localObj && localRev > serverRev && localRev > 0) {
            const restoreGuardKey = bootId + ":" + String(localRev);
            if (window.__qfTjLastRestoredGuard !== restoreGuardKey) {
                window.__qfTjLastRestoredGuard = restoreGuardKey;
                setTriggerValue("restore", {
                    nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 8),
                    updated_at_ms: localRev,
                    rows: localObj.rows,
                });
            }
            return;
        }

        // Case 2: Server has newer revision (user just saved/edited/deleted, or GitHub synced)
        // or localStorage is not yet initialized.
        if (!localObj || serverRev > localRev || (serverRev === localRev && serverRev > 0 && serverSig !== localSig)) {
            const payload = {
                schema_version: 2,
                updated_at_ms: serverRev,
                sig: serverSig,
                rows: serverRows,
            };
            try {
                window.localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
                if (serverRows.length > 0) {
                    window.localStorage.setItem(BACKUP_KEY, JSON.stringify(payload));
                }
            } catch (e) {}
        }
    } catch (e) {}
}
"""

_TJ_SYNC_COMPONENT = None
if hasattr(st, "components") and hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
    try:
        _TJ_SYNC_COMPONENT = st.components.v2.component(
            "quantifi_trade_journal_sync_bridge",
            html=_TJ_SYNC_HTML,
            css=_TJ_SYNC_CSS,
            js=_TJ_SYNC_JS,
        )
    except Exception:
        _TJ_SYNC_COMPONENT = None


def _compute_snapshot_sig(rows: List[Dict[str, Any]]) -> str:
    try:
        blob = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return str(len(rows))


def render_trade_journal_sync_bridge(
    snapshot: Dict[str, Any],
    boot_id: str,
    key: str = "tj_browser_sync_bridge",
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Renders the zero-height v2 sync bridge component.
    Returns `(restore_payload_or_None, used_v2_bool)`.
    """
    if _TJ_SYNC_COMPONENT is None:
        return None, False

    rows = snapshot.get("rows") or []
    updated_at_ms = int(snapshot.get("updated_at_ms") or 0)
    payload = {
        "boot_id": str(boot_id or ""),
        "updated_at_ms": updated_at_ms,
        "rows": rows,
        "sig": _compute_snapshot_sig(rows),
    }

    try:
        res = _TJ_SYNC_COMPONENT(
            data=payload,
            key=key,
            on_restore_change=lambda: None,
        )
    except Exception:
        return None, False

    restore_val = None
    if res is not None:
        if hasattr(res, "get"):
            restore_val = res.get("restore")
        elif hasattr(res, "restore"):
            restore_val = getattr(res, "restore", None)
    return restore_val, True

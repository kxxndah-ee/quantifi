"""
Interactive Screener Table Component (Streamlit Components v2).
Renders a high-density, sortable, multi-checkbox + clickable stock-name table
with genuinely centered column headers and centered '시장' / '코드' cells.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
import pandas as pd
import streamlit as st

_SCREENER_TABLE_HTML = '<div id="sc-tbl-root"></div>'

_SCREENER_TABLE_CSS = """
#sc-tbl-root {
    width: 100%;
    box-sizing: border-box;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
}
.sc-tbl-wrap {
    width: 100%;
    overflow: auto;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
    box-sizing: border-box;
}
.sc-tbl {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 13px;
    color: #1E293B;
}
.sc-tbl thead th {
    position: sticky;
    top: 0;
    z-index: 3;
    background: #F8FAFC;
    color: #64748B;
    font-size: 12px;
    font-weight: 600;
    text-align: center;
    vertical-align: middle;
    white-space: nowrap;
    padding: 8px 10px;
    border-bottom: 1px solid #E2E8F0;
    border-right: 1px solid #F1F5F9;
    cursor: pointer;
    user-select: none;
    box-sizing: border-box;
}
.sc-tbl thead th:last-child {
    border-right: none;
}
.sc-tbl thead th:hover {
    background: #F1F5F9;
    color: #0F172A;
}
.sc-tbl thead th.sc-th-chk {
    width: 36px;
    min-width: 36px;
    max-width: 36px;
    padding: 6px 6px;
    cursor: default;
}
.sc-tbl tbody td {
    padding: 7px 10px;
    border-bottom: 1px solid #F1F5F9;
    border-right: 1px solid #F8FAFC;
    vertical-align: middle;
    white-space: nowrap;
    line-height: 1.35;
    box-sizing: border-box;
}
.sc-tbl tbody td:last-child {
    border-right: none;
}
.sc-tbl tbody tr:last-child td {
    border-bottom: none;
}
.sc-tbl tbody tr:hover td {
    background: #F8FAFC;
}
.sc-tbl tbody tr.is-checked td {
    background: #F1F5F9;
}
.sc-tbl tbody tr.is-clicked td {
    background: #EFF6FF;
}
.sc-td-chk {
    text-align: center;
    width: 36px;
    min-width: 36px;
    max-width: 36px;
    padding: 6px 6px !important;
}
.sc-td-center {
    text-align: center;
}
.sc-td-left {
    text-align: left;
}
.sc-td-num {
    text-align: right;
    font-variant-numeric: tabular-nums;
}
.sc-td-reason {
    text-align: left;
    max-width: 340px;
    overflow: hidden;
    text-overflow: ellipsis;
}
.sc-name-btn {
    background: none;
    border: none;
    padding: 0;
    margin: 0;
    font: inherit;
    font-weight: 600;
    color: #0F172A;
    cursor: pointer;
    text-align: left;
}
.sc-name-btn:hover {
    color: #1D4ED8;
    text-decoration: underline;
}
.sc-chk-input {
    width: 15px;
    height: 15px;
    cursor: pointer;
    accent-color: #334155;
    vertical-align: middle;
    margin: 0;
}
.sc-score-wrap {
    display: inline-flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
    width: 100%;
    min-width: 112px;
}
.sc-score-track {
    flex: 1 1 auto;
    height: 6px;
    background: #E2E8F0;
    border-radius: 3px;
    overflow: hidden;
    min-width: 56px;
}
.sc-score-fill {
    height: 100%;
    background: #475569;
    border-radius: 3px;
}
.sc-score-val {
    font-size: 12px;
    color: #334155;
    font-variant-numeric: tabular-nums;
    min-width: 38px;
    text-align: right;
}
.sc-sort-ind {
    margin-left: 4px;
    font-size: 10px;
    color: #2563EB;
}
"""

_SCREENER_TABLE_JS = """
export default function(component) {
    const { data, setStateValue, parentElement } = component;
    const root = parentElement.querySelector("#sc-tbl-root");
    if (!root || !data) return;

    const columns = Array.isArray(data.columns) ? data.columns : [];
    const baseRows = Array.isArray(data.rows) ? data.rows : [];
    const tableHeight = Number(data.height) || 390;

    const codeByIdx = {};
    baseRows.forEach((r) => {
        if (r && r.raw && r.raw.code !== undefined) {
            codeByIdx[r.orig_idx] = String(r.raw.code).trim();
        }
    });

    let checkedSet = new Set(Array.isArray(data.selected_rows) ? data.selected_rows : []);
    let clickedRow = (typeof data.clicked_row === "number") ? data.clicked_row : null;

    if (!root.__scSortState) {
        root.__scSortState = { key: null, asc: false };
    }
    if (!root.__scScrollState) {
        root.__scScrollState = { top: 0, left: 0 };
    }
    const sortState = root.__scSortState;

    function emitSelection() {
        const rowsArr = Array.from(checkedSet).sort((a, b) => a - b);
        const codesArr = rowsArr.map((i) => codeByIdx[i]).filter((c) => Boolean(c));
        const clickedCode = (clickedRow !== null && codeByIdx[clickedRow]) ? codeByIdx[clickedRow] : null;
        setStateValue("selection", {
            rows: rowsArr,
            clicked_row: clickedRow,
            codes: codesArr,
            clicked_code: clickedCode
        });
    }

    function getSortedRows() {
        const list = baseRows.slice();
        if (!sortState.key) return list;
        const colDef = columns.find((c) => c.key === sortState.key);
        if (!colDef) return list;
        const isNum = colDef.type === "number" || colDef.type === "progress";
        list.sort((a, b) => {
            const va = a.raw ? a.raw[sortState.key] : "";
            const vb = b.raw ? b.raw[sortState.key] : "";
            if (isNum) {
                const na = Number(va);
                const nb = Number(vb);
                const fa = Number.isFinite(na) ? na : -Infinity;
                const fb = Number.isFinite(nb) ? nb : -Infinity;
                return sortState.asc ? (fa - fb) : (fb - fa);
            }
            const sa = String(va ?? "");
            const sb = String(vb ?? "");
            return sortState.asc ? sa.localeCompare(sb, "ko") : sb.localeCompare(sa, "ko");
        });
        return list;
    }

    function render() {
        const prevWrap = root.querySelector(".sc-tbl-wrap");
        if (prevWrap) {
            root.__scScrollState.top = prevWrap.scrollTop;
            root.__scScrollState.left = prevWrap.scrollLeft;
        }

        root.innerHTML = "";
        const wrap = document.createElement("div");
        wrap.className = "sc-tbl-wrap";
        wrap.style.maxHeight = tableHeight + "px";
        wrap.onscroll = () => {
            root.__scScrollState.top = wrap.scrollTop;
            root.__scScrollState.left = wrap.scrollLeft;
        };

        const table = document.createElement("table");
        table.className = "sc-tbl";

        // THEAD
        const thead = document.createElement("thead");
        const headTr = document.createElement("tr");

        const thChk = document.createElement("th");
        thChk.className = "sc-th-chk";
        const allChk = document.createElement("input");
        allChk.type = "checkbox";
        allChk.className = "sc-chk-input";
        allChk.checked = baseRows.length > 0 && checkedSet.size === baseRows.length;
        allChk.onchange = () => {
            if (allChk.checked) {
                baseRows.forEach((r) => checkedSet.add(r.orig_idx));
            } else {
                checkedSet.clear();
            }
            clickedRow = null;
            render();
            emitSelection();
        };
        thChk.appendChild(allChk);
        headTr.appendChild(thChk);

        columns.forEach((col) => {
            const th = document.createElement("th");
            if (col.title) th.title = col.title;
            const lbl = document.createElement("span");
            lbl.textContent = col.label;
            th.appendChild(lbl);
            if (sortState.key === col.key) {
                const ind = document.createElement("span");
                ind.className = "sc-sort-ind";
                ind.textContent = sortState.asc ? "▲" : "▼";
                th.appendChild(ind);
            }
            th.onclick = () => {
                if (sortState.key === col.key) {
                    sortState.asc = !sortState.asc;
                } else {
                    sortState.key = col.key;
                    sortState.asc = (col.key === "name" || col.key === "code" || col.key === "market");
                }
                render();
            };
            headTr.appendChild(th);
        });
        thead.appendChild(headTr);
        table.appendChild(thead);

        // TBODY
        const tbody = document.createElement("tbody");
        const sortedRows = getSortedRows();
        sortedRows.forEach((rowObj) => {
            const origIdx = rowObj.orig_idx;
            const tr = document.createElement("tr");
            if (checkedSet.has(origIdx)) tr.classList.add("is-checked");
            if (clickedRow === origIdx) tr.classList.add("is-clicked");

            const tdChk = document.createElement("td");
            tdChk.className = "sc-td-chk";
            const cb = document.createElement("input");
            cb.type = "checkbox";
            cb.className = "sc-chk-input";
            cb.checked = checkedSet.has(origIdx);
            cb.onchange = () => {
                if (cb.checked) {
                    checkedSet.add(origIdx);
                } else {
                    checkedSet.delete(origIdx);
                }
                clickedRow = null;
                render();
                emitSelection();
            };
            tdChk.appendChild(cb);
            tr.appendChild(tdChk);

            columns.forEach((col) => {
                const td = document.createElement("td");
                const dispVal = rowObj.disp ? rowObj.disp[col.key] : "";
                const rawVal = rowObj.raw ? rowObj.raw[col.key] : "";

                if (col.key === "name") {
                    td.className = "sc-td-left";
                    const btn = document.createElement("button");
                    btn.type = "button";
                    btn.className = "sc-name-btn";
                    btn.textContent = String(dispVal ?? "");
                    btn.onclick = () => {
                        clickedRow = (clickedRow === origIdx) ? null : origIdx;
                        render();
                        emitSelection();
                    };
                    td.appendChild(btn);
                } else if (col.type === "progress") {
                    td.className = "sc-td-num";
                    const pWrap = document.createElement("div");
                    pWrap.className = "sc-score-wrap";
                    const track = document.createElement("div");
                    track.className = "sc-score-track";
                    const fill = document.createElement("div");
                    fill.className = "sc-score-fill";
                    const pct = Math.max(0, Math.min(100, Number(rawVal) || 0));
                    fill.style.width = pct.toFixed(1) + "%";
                    track.appendChild(fill);
                    const valSpan = document.createElement("span");
                    valSpan.className = "sc-score-val";
                    valSpan.textContent = String(dispVal ?? "");
                    pWrap.appendChild(track);
                    pWrap.appendChild(valSpan);
                    td.appendChild(pWrap);
                } else {
                    if (col.align === "center") {
                        td.className = "sc-td-center";
                    } else if (col.align === "right") {
                        td.className = "sc-td-num";
                    } else if (col.key === "reason_summary") {
                        td.className = "sc-td-reason";
                        td.title = String(dispVal ?? "");
                    } else {
                        td.className = "sc-td-left";
                    }
                    td.textContent = String(dispVal ?? "");
                }
                tr.appendChild(td);
            });

            tbody.appendChild(tr);
        });
        table.appendChild(tbody);
        wrap.appendChild(table);
        root.appendChild(wrap);

        wrap.scrollTop = root.__scScrollState.top || 0;
        wrap.scrollLeft = root.__scScrollState.left || 0;
    }

    render();
}
"""

_SCREENER_TABLE_COMPONENT = None
if hasattr(st, "components") and hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
    try:
        _SCREENER_TABLE_COMPONENT = st.components.v2.component(
            "quantifi_screener_centered_table",
            html=_SCREENER_TABLE_HTML,
            css=_SCREENER_TABLE_CSS,
            js=_SCREENER_TABLE_JS,
        )
    except Exception:
        _SCREENER_TABLE_COMPONENT = None


SCREENER_COLUMN_SPECS: List[Dict[str, str]] = [
    {"key": "market", "label": "시장", "align": "center", "type": "text", "title": ""},
    {"key": "code", "label": "코드", "align": "center", "type": "text", "title": ""},
    {"key": "name", "label": "종목명", "align": "left", "type": "text", "title": "종목명 클릭 시 정밀 진단 및 Q&A 자동 연동"},
    {"key": "close", "label": "현재가", "align": "right", "type": "number", "title": "현재 체결가"},
    {"key": "expected_upside_pct", "label": "예상 상승률", "align": "right", "type": "number", "title": "현시각 이후 당일 동적 예상 추가 상승률 (Q&A와 동일 기준)"},
    {"key": "change_pct", "label": "현재가", "align": "right", "type": "number", "title": "전일 종가 대비 현재가 등락률"},
    {"key": "open_pct", "label": "시가", "align": "right", "type": "number", "title": "전일 종가 대비 당일 시초가 등락률"},
    {"key": "high_pct", "label": "고가", "align": "right", "type": "number", "title": "전일 종가 대비 당일 최고가 등락률"},
    {"key": "low_pct", "label": "저가", "align": "right", "type": "number", "title": "전일 종가 대비 당일 최저가 등락률"},
    {"key": "score", "label": "익일스코어", "align": "right", "type": "progress", "title": "퀀트 익일 스코어 (100점 만점)"},
    {"key": "label", "label": "전망", "align": "left", "type": "text", "title": ""},
    {"key": "premarket_sector_tag", "label": "미장 섹터 연동", "align": "left", "type": "text", "title": ""},
    {"key": "gap_anomaly_tag", "label": "시초 갭 검증", "align": "left", "type": "text", "title": ""},
    {"key": "reason_summary", "label": "선정 핵심 근거", "align": "left", "type": "text", "title": ""},
    {"key": "vol_ratio", "label": "거래량비", "align": "right", "type": "number", "title": "전일 대비 거래량 배수"},
    {"key": "rsi", "label": "RSI", "align": "right", "type": "number", "title": "RSI(14)"},
]


def _safe_num(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (ValueError, TypeError):
        return default


def build_screener_table_payload(
    df: pd.DataFrame,
    height: int = 390,
    selected_rows: Optional[List[int]] = None,
    clicked_row: Optional[int] = None,
) -> Dict[str, Any]:
    """Serializes the screener DataFrame into a safe JSON payload for the centered v2 table."""
    active_cols = [spec for spec in SCREENER_COLUMN_SPECS if spec["key"] in df.columns]
    rows_payload: List[Dict[str, Any]] = []

    for orig_idx, (_, row) in enumerate(df.iterrows()):
        raw_map: Dict[str, Any] = {}
        disp_map: Dict[str, str] = {}
        for spec in active_cols:
            k = spec["key"]
            v = row.get(k)
            if k == "close":
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"{int(round(nv)):,}원"
            elif k == "expected_upside_pct":
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"+{nv:.1f}%" if nv >= 0 else f"{nv:.1f}%"
            elif k in ("change_pct", "open_pct", "high_pct", "low_pct"):
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"{nv:+.2f}%"
            elif k == "score":
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"{nv:.1f}점"
            elif k == "vol_ratio":
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"{nv:.1f}배"
            elif k == "rsi":
                nv = _safe_num(v, 0.0)
                raw_map[k] = nv
                disp_map[k] = f"{nv:.1f}"
            else:
                sv = "" if (v is None or (isinstance(v, float) and math.isnan(v))) else str(v)
                raw_map[k] = sv
                disp_map[k] = sv
        rows_payload.append({"orig_idx": orig_idx, "raw": raw_map, "disp": disp_map})

    valid_sel = [r for r in (selected_rows or []) if isinstance(r, int) and 0 <= r < len(df)]
    valid_click = clicked_row if (isinstance(clicked_row, int) and 0 <= clicked_row < len(df)) else None

    return {
        "columns": active_cols,
        "rows": rows_payload,
        "height": int(max(120, height)),
        "selected_rows": valid_sel,
        "clicked_row": valid_click,
    }


def resolve_selection_indices(
    df: pd.DataFrame,
    sel_state: Optional[Dict[str, Any]],
) -> Tuple[List[int], Optional[int]]:
    """
    Maps component selection state back to valid positional indices in `df`.
    Prefers stable stock `codes`/`clicked_code` when available so Streamlit
    re-sorting or filtering preserves exact stock selections without index drift.
    """
    if not isinstance(sel_state, dict) or len(df) == 0:
        return [], None

    df_len = len(df)
    code_to_idx: Dict[str, int] = {}
    if "code" in df.columns:
        for i, val in enumerate(df["code"].tolist()):
            c = str(val).strip()
            if c and c not in code_to_idx:
                code_to_idx[c] = i

    checked_rows: List[int] = []
    if code_to_idx and isinstance(sel_state.get("codes"), list):
        for c in sel_state["codes"]:
            idx = code_to_idx.get(str(c).strip())
            if idx is not None and idx not in checked_rows:
                checked_rows.append(idx)
    else:
        for r in (sel_state.get("rows") or []):
            if isinstance(r, int) and 0 <= r < df_len and r not in checked_rows:
                checked_rows.append(r)

    clicked_row: Optional[int] = None
    if code_to_idx and "clicked_code" in sel_state:
        cc = sel_state.get("clicked_code")
        if cc is not None:
            clicked_row = code_to_idx.get(str(cc).strip())
    else:
        rc = sel_state.get("clicked_row")
        if isinstance(rc, int) and 0 <= rc < df_len:
            clicked_row = rc

    return checked_rows, clicked_row


def render_centered_screener_table(
    df: pd.DataFrame,
    height: int = 390,
    key: str = "screener_result_grid",
) -> Tuple[List[int], Optional[int], bool]:
    """
    Renders the centered interactive screener table using Streamlit Components v2.
    Returns `(merged_selected_rows, clicked_name_row, used_v2_component)`.
    If Components v2 is unavailable, returns `([], None, False)` so caller can fallback to `st.dataframe`.
    """
    if _SCREENER_TABLE_COMPONENT is None:
        return [], None, False

    prev_state = st.session_state.get(key)
    prev_sel_dict = None
    if prev_state is not None:
        prev_sel_dict = getattr(prev_state, "selection", None)
        if prev_sel_dict is None and isinstance(prev_state, dict):
            prev_sel_dict = prev_state.get("selection")

    prev_rows, prev_click = resolve_selection_indices(df, prev_sel_dict)

    payload = build_screener_table_payload(
        df,
        height=height,
        selected_rows=prev_rows,
        clicked_row=prev_click,
    )
    res = _SCREENER_TABLE_COMPONENT(
        data=payload,
        key=key,
        default={"selection": {"rows": [], "clicked_row": None, "codes": [], "clicked_code": None}},
        width="stretch",
        height="content",
        on_selection_change=lambda: None,
    )

    sel_state = getattr(res, "selection", None)
    if sel_state is None and isinstance(res, dict):
        sel_state = res.get("selection")

    checked_rows, clicked_row = resolve_selection_indices(df, sel_state)
    merged = list(checked_rows)
    if clicked_row is not None and clicked_row not in merged:
        merged.append(clicked_row)

    return merged, clicked_row, True

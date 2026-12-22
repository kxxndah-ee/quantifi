"""
Interactive Editable Trade Journal Table Component (Streamlit Components v2).
Provides:
- Checkbox column immediately before `No` (with select-all header checkbox) for 1-click deletion
- Genuinely centered column headers across all columns
- Clean 2-line `일시` display (line 1: 매수, line 2: 매도)
- Right-aligned `수량`, `매수가`, `매도가`, `순수익률(%)`, `보유(분)`
- Centered `No`, `코드`, `전략`, `구분`
- Double-click any editable cell to modify inline, then click [수정] to persist & recalculate
"""

from typing import Any, Dict, List, Optional, Tuple
import pandas as pd
import streamlit as st

from src.database.trade_journal import (
    TRADE_STRATEGY_OPTIONS,
    TRADE_EXIT_REASON_OPTIONS,
)

_TJ_TABLE_HTML = '<div id="tj-tbl-root"></div>'

_TJ_TABLE_CSS = """
#tj-tbl-root {
    width: 100%;
    box-sizing: border-box;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Malgun Gothic", "Apple SD Gothic Neo", sans-serif;
}
.tj-tbl-wrap {
    width: 100%;
    overflow-x: auto;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    background: #FFFFFF;
    box-sizing: border-box;
}
.tj-tbl {
    width: 100%;
    border-collapse: separate;
    border-spacing: 0;
    font-size: 13px;
    color: #1E293B;
}
.tj-tbl thead th {
    background: #F8FAFC;
    color: #475569;
    font-size: 12px;
    font-weight: 600;
    text-align: center !important;
    vertical-align: middle;
    white-space: nowrap;
    padding: 9px 10px;
    border-bottom: 1px solid #E2E8F0;
    border-right: 1px solid #F1F5F9;
    user-select: none;
    box-sizing: border-box;
}
.tj-tbl thead th:last-child {
    border-right: none;
}
.tj-tbl thead th.tj-th-chk,
.tj-tbl tbody td.tj-td-chk {
    width: 36px;
    min-width: 36px;
    max-width: 36px;
    text-align: center !important;
    padding: 6px 6px !important;
}
.tj-tbl tbody td {
    padding: 7px 10px;
    border-bottom: 1px solid #F1F5F9;
    border-right: 1px solid #F8FAFC;
    vertical-align: middle;
    white-space: nowrap;
    line-height: 1.38;
    box-sizing: border-box;
}
.tj-tbl tbody td:last-child {
    border-right: none;
}
.tj-tbl tbody tr:last-child td {
    border-bottom: none;
}
.tj-tbl tbody tr:hover td {
    background: #F8FAFC;
}
.tj-tbl tbody tr.is-checked td {
    background: #F1F5F9;
}
.tj-tbl tbody td.is-editable {
    cursor: text;
}
.tj-tbl tbody td.is-dirty {
    background: #EFF6FF !important;
    box-shadow: inset 0 0 0 1px #93C5FD;
}
.tj-td-center {
    text-align: center !important;
}
.tj-td-left {
    text-align: left !important;
}
.tj-td-right {
    text-align: right !important;
    font-variant-numeric: tabular-nums;
}
.tj-td-name {
    text-align: left !important;
    font-weight: 600;
    color: #0F172A;
}
.tj-dt-cell {
    display: flex;
    flex-direction: column;
    gap: 2px;
    line-height: 1.35;
    font-variant-numeric: tabular-nums;
    min-width: 158px;
}
.tj-dt-line {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12px;
    color: #1E293B;
}
.tj-dt-tag {
    display: inline-block;
    font-size: 10.5px;
    font-weight: 700;
    padding: 0px 4px;
    border-radius: 3px;
    line-height: 1.45;
}
.tj-dt-buy {
    background: #FEE2E2;
    color: #B91C1C;
}
.tj-dt-sell {
    background: #DBEAFE;
    color: #1D4ED8;
}
.tj-ret-pos {
    color: #DC2626;
    font-weight: 700;
}
.tj-ret-neg {
    color: #2563EB;
    font-weight: 700;
}
.tj-ret-flat {
    color: #475569;
    font-weight: 600;
}
.tj-chk-input {
    width: 15px;
    height: 15px;
    cursor: pointer;
    accent-color: #334155;
    vertical-align: middle;
    margin: 0;
}
.tj-inline-input,
.tj-inline-select {
    width: 100%;
    min-width: 64px;
    height: 28px;
    padding: 2px 6px;
    font-size: 12.5px;
    font-family: inherit;
    color: #0F172A;
    background: #FFFFFF;
    border: 1.5px solid #2563EB;
    border-radius: 4px;
    outline: none;
    box-sizing: border-box;
}
.tj-dt-edit-box {
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 170px;
}
.tj-dt-edit-row {
    display: flex;
    align-items: center;
    gap: 4px;
}
.tj-dt-edit-row input {
    flex: 1 1 auto;
    height: 24px;
    padding: 1px 5px;
    font-size: 12px;
    border: 1px solid #2563EB;
    border-radius: 3px;
    outline: none;
    box-sizing: border-box;
    min-width: 125px;
}
.tj-action-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-top: 8px;
    flex-wrap: wrap;
}
.tj-hint {
    font-size: 12px;
    color: #64748B;
}
.tj-hint.is-warn {
    color: #B45309;
    font-weight: 600;
}
.tj-btn-group {
    display: flex;
    align-items: center;
    gap: 8px;
    margin-left: auto;
}
.tj-btn {
    min-width: 88px;
    height: 36px;
    padding: 0 16px;
    border-radius: 5px;
    font-size: 13px;
    font-weight: 600;
    font-family: inherit;
    cursor: pointer;
    box-sizing: border-box;
    transition: all 0.14s ease;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    color: #1E293B;
}
.tj-btn:hover {
    background: #F1F5F9;
    border-color: #94A3B8;
}
.tj-btn-primary {
    background: #475569;
    border-color: #334155;
    color: #FFFFFF;
}
.tj-btn-primary:hover {
    background: #334155;
    border-color: #1E293B;
}
.tj-btn-danger:hover {
    background: #FEF2F2;
    border-color: #FCA5A5;
    color: #B91C1C;
}
"""

_TJ_TABLE_JS = """
export default function(component) {
    const { data, parentElement, setTriggerValue } = component;
    const root = parentElement.querySelector("#tj-tbl-root");
    if (!root || !data) return;

    const baseRows = Array.isArray(data.rows) ? data.rows : [];
    const strategyOpts = Array.isArray(data.strategy_options) ? data.strategy_options : [];
    const reasonOpts = Array.isArray(data.exit_reason_options) ? data.exit_reason_options : [];
    const dataSig = String(data.sig || "");

    if (root.__tjDataSig !== dataSig) {
        root.__tjDataSig = dataSig;
        root.__tjChecked = new Set();
        root.__tjDrafts = {};
        root.__tjEditing = null;
        root.__tjHint = "";
        root.__tjHintWarn = false;
    }

    const checkedSet = root.__tjChecked;
    const drafts = root.__tjDrafts;

    function getRowVal(row, key) {
        const d = drafts[row.id];
        if (d && Object.prototype.hasOwnProperty.call(d, key)) {
            return d[key];
        }
        return row[key];
    }

    function isCellDirty(row, key) {
        const d = drafts[row.id];
        if (!d) return false;
        if (key === "datetime") {
            return (
                (Object.prototype.hasOwnProperty.call(d, "buy_dt") && String(d.buy_dt) !== String(row.buy_dt)) ||
                (Object.prototype.hasOwnProperty.call(d, "sell_dt") && String(d.sell_dt) !== String(row.sell_dt))
            );
        }
        return Object.prototype.hasOwnProperty.call(d, key) && String(d[key] ?? "") !== String(row[key] ?? "");
    }

    function setDraftField(row, key, val) {
        if (!drafts[row.id]) drafts[row.id] = {};
        if (String(val ?? "") === String(row[key] ?? "")) {
            delete drafts[row.id][key];
            if (Object.keys(drafts[row.id]).length === 0) {
                delete drafts[row.id];
            }
        } else {
            drafts[row.id][key] = val;
        }
    }

    function fmtNum(v) {
        if (v === null || v === undefined || v === "") return "-";
        const n = Number(String(v).replace(/,/g, ""));
        if (!Number.isFinite(n)) return String(v);
        return Math.round(n).toLocaleString("ko-KR");
    }

    function commitActiveEditor() {
        const ed = root.__tjEditing;
        if (!ed) return;
        const row = baseRows.find((r) => r.id === ed.id);
        if (row && ed.getValue) {
            const res = ed.getValue();
            if (ed.key === "datetime") {
                setDraftField(row, "buy_dt", res.buy_dt);
                setDraftField(row, "sell_dt", res.sell_dt);
            } else {
                setDraftField(row, ed.key, res);
            }
        }
        root.__tjEditing = null;
    }

    const columns = [
        { key: "no", label: "No", cls: "tj-td-center", editable: false },
        { key: "datetime", label: "일시", cls: "tj-td-left", editable: true },
        { key: "name", label: "종목명", cls: "tj-td-name", editable: true },
        { key: "code", label: "코드", cls: "tj-td-center", editable: true },
        { key: "strategy_mode", label: "전략", cls: "tj-td-center", editable: true, type: "select", options: strategyOpts },
        { key: "shares", label: "수량", cls: "tj-td-right", editable: true, type: "number" },
        { key: "entry_price", label: "매수가", cls: "tj-td-right", editable: true, type: "number" },
        { key: "exit_price", label: "매도가", cls: "tj-td-right", editable: true, type: "number" },
        { key: "return_disp", label: "수익률(%)", cls: "tj-td-right", editable: false },
        { key: "trading_cost", label: "매매비용", cls: "tj-td-right", editable: true, type: "number" },
        { key: "commission", label: "수수료", cls: "tj-td-right", editable: true, type: "number" },
        { key: "tax", label: "세금", cls: "tj-td-right", editable: true, type: "number" },
        { key: "hold_disp", label: "보유(분)", cls: "tj-td-right", editable: false },
        { key: "exit_reason", label: "구분", cls: "tj-td-center", editable: true, type: "select", options: reasonOpts },
        { key: "notes", label: "메모", cls: "tj-td-left", editable: true },
    ];

    function render() {
        root.innerHTML = "";
        const wrap = document.createElement("div");
        wrap.className = "tj-tbl-wrap";

        const table = document.createElement("table");
        table.className = "tj-tbl";

        const thead = document.createElement("thead");
        const htr = document.createElement("tr");

        const thChk = document.createElement("th");
        thChk.className = "tj-th-chk";
        const allChk = document.createElement("input");
        allChk.type = "checkbox";
        allChk.className = "tj-chk-input";
        allChk.checked = baseRows.length > 0 && checkedSet.size === baseRows.length;
        allChk.indeterminate = checkedSet.size > 0 && checkedSet.size < baseRows.length;
        allChk.addEventListener("change", () => {
            if (allChk.checked) {
                baseRows.forEach((r) => checkedSet.add(r.id));
            } else {
                checkedSet.clear();
            }
            root.__tjHint = "";
            root.__tjHintWarn = false;
            render();
        });
        thChk.appendChild(allChk);
        htr.appendChild(thChk);

        columns.forEach((col) => {
            const th = document.createElement("th");
            th.textContent = col.label;
            htr.appendChild(th);
        });
        thead.appendChild(htr);
        table.appendChild(thead);

        const tbody = document.createElement("tbody");
        baseRows.forEach((row) => {
            const tr = document.createElement("tr");
            if (checkedSet.has(row.id)) tr.classList.add("is-checked");

            const tdChk = document.createElement("td");
            tdChk.className = "tj-td-chk";
            const rChk = document.createElement("input");
            rChk.type = "checkbox";
            rChk.className = "tj-chk-input";
            rChk.checked = checkedSet.has(row.id);
            rChk.addEventListener("change", () => {
                if (rChk.checked) checkedSet.add(row.id);
                else checkedSet.delete(row.id);
                root.__tjHint = "";
                root.__tjHintWarn = false;
                render();
            });
            tdChk.appendChild(rChk);
            tr.appendChild(tdChk);

            columns.forEach((col) => {
                const td = document.createElement("td");
                td.className = col.cls;
                if (col.editable) td.classList.add("is-editable");
                if (isCellDirty(row, col.key)) td.classList.add("is-dirty");

                const isEditingHere = root.__tjEditing && root.__tjEditing.id === row.id && root.__tjEditing.key === col.key;

                if (isEditingHere) {
                    if (col.key === "datetime") {
                        const box = document.createElement("div");
                        box.className = "tj-dt-edit-box";
                        const rBuy = document.createElement("div");
                        rBuy.className = "tj-dt-edit-row";
                        const bTag = document.createElement("span");
                        bTag.className = "tj-dt-tag tj-dt-buy";
                        bTag.textContent = "매수";
                        const bInp = document.createElement("input");
                        bInp.type = "text";
                        bInp.value = String(getRowVal(row, "buy_dt") || "");
                        bInp.placeholder = "YYYY-MM-DD HH:MM";
                        rBuy.appendChild(bTag);
                        rBuy.appendChild(bInp);

                        const rSell = document.createElement("div");
                        rSell.className = "tj-dt-edit-row";
                        const sTag = document.createElement("span");
                        sTag.className = "tj-dt-tag tj-dt-sell";
                        sTag.textContent = "매도";
                        const sInp = document.createElement("input");
                        sInp.type = "text";
                        sInp.value = String(getRowVal(row, "sell_dt") || "");
                        sInp.placeholder = "YYYY-MM-DD HH:MM";
                        rSell.appendChild(sTag);
                        rSell.appendChild(sInp);

                        box.appendChild(rBuy);
                        box.appendChild(rSell);
                        td.appendChild(box);

                        root.__tjEditing.getValue = () => ({
                            buy_dt: bInp.value.trim(),
                            sell_dt: sInp.value.trim(),
                        });

                        const finishIfOutside = () => {
                            setTimeout(() => {
                                const active = parentElement.ownerDocument.activeElement;
                                if (active !== bInp && active !== sInp && root.__tjEditing && root.__tjEditing.id === row.id && root.__tjEditing.key === "datetime") {
                                    commitActiveEditor();
                                    render();
                                }
                            }, 80);
                        };
                        [bInp, sInp].forEach((inp) => {
                            inp.addEventListener("blur", finishIfOutside);
                            inp.addEventListener("keydown", (ev) => {
                                if (ev.key === "Enter") {
                                    ev.preventDefault();
                                    commitActiveEditor();
                                    render();
                                } else if (ev.key === "Escape") {
                                    root.__tjEditing = null;
                                    render();
                                }
                            });
                        });
                        setTimeout(() => bInp.focus(), 0);
                    } else if (col.type === "select") {
                        const sel = document.createElement("select");
                        sel.className = "tj-inline-select";
                        const curVal = String(getRowVal(row, col.key) || "");
                        (col.options || []).forEach((opt) => {
                            const o = document.createElement("option");
                            o.value = opt;
                            o.textContent = opt;
                            if (opt === curVal) o.selected = true;
                            sel.appendChild(o);
                        });
                        td.appendChild(sel);
                        root.__tjEditing.getValue = () => sel.value;
                        sel.addEventListener("change", () => {
                            commitActiveEditor();
                            render();
                        });
                        sel.addEventListener("blur", () => {
                            commitActiveEditor();
                            render();
                        });
                        sel.addEventListener("keydown", (ev) => {
                            if (ev.key === "Escape") {
                                root.__tjEditing = null;
                                render();
                            }
                        });
                        setTimeout(() => sel.focus(), 0);
                    } else {
                        const inp = document.createElement("input");
                        inp.className = "tj-inline-input";
                        inp.type = "text";
                        const rawV = getRowVal(row, col.key);
                        inp.value = (rawV === null || rawV === undefined) ? "" : String(rawV);
                        td.appendChild(inp);
                        root.__tjEditing.getValue = () => inp.value.trim();
                        inp.addEventListener("blur", () => {
                            commitActiveEditor();
                            render();
                        });
                        inp.addEventListener("keydown", (ev) => {
                            if (ev.key === "Enter") {
                                ev.preventDefault();
                                commitActiveEditor();
                                render();
                            } else if (ev.key === "Escape") {
                                root.__tjEditing = null;
                                render();
                            }
                        });
                        setTimeout(() => { inp.focus(); inp.select(); }, 0);
                    }
                } else {
                    if (col.key === "datetime") {
                        const dtWrap = document.createElement("div");
                        dtWrap.className = "tj-dt-cell";
                        const buyVal = String(getRowVal(row, "buy_dt") || "-");
                        const sellVal = String(getRowVal(row, "sell_dt") || "").trim() || "보유중";

                        const l1 = document.createElement("div");
                        l1.className = "tj-dt-line";
                        const bTag = document.createElement("span");
                        bTag.className = "tj-dt-tag tj-dt-buy";
                        bTag.textContent = "매수";
                        l1.appendChild(bTag);
                        l1.appendChild(document.createTextNode(buyVal));

                        const l2 = document.createElement("div");
                        l2.className = "tj-dt-line";
                        const sTag = document.createElement("span");
                        sTag.className = "tj-dt-tag tj-dt-sell";
                        sTag.textContent = "매도";
                        l2.appendChild(sTag);
                        l2.appendChild(document.createTextNode(sellVal));

                        dtWrap.appendChild(l1);
                        dtWrap.appendChild(l2);
                        td.appendChild(dtWrap);
                    } else if (col.key === "return_disp") {
                        const txt = String(row.return_disp || "-");
                        const sp = document.createElement("span");
                        if (txt.startsWith("+")) sp.className = "tj-ret-pos";
                        else if (txt.startsWith("-")) sp.className = "tj-ret-neg";
                        else sp.className = "tj-ret-flat";
                        sp.textContent = txt;
                        td.appendChild(sp);
                    } else if (col.type === "number") {
                        td.textContent = fmtNum(getRowVal(row, col.key));
                    } else {
                        const val = getRowVal(row, col.key);
                        td.textContent = (val === null || val === undefined) ? "" : String(val);
                    }

                    if (col.editable) {
                        td.addEventListener("dblclick", () => {
                            commitActiveEditor();
                            root.__tjEditing = { id: row.id, key: col.key };
                            root.__tjHint = "";
                            root.__tjHintWarn = false;
                            render();
                        });
                    }
                }

                tr.appendChild(td);
            });

            tbody.appendChild(tr);
        });

        table.appendChild(tbody);
        wrap.appendChild(table);
        root.appendChild(wrap);

        // Action bar directly below table
        const bar = document.createElement("div");
        bar.className = "tj-action-bar";

        const hint = document.createElement("div");
        hint.className = "tj-hint" + (root.__tjHintWarn ? " is-warn" : "");
        const dirtyCount = Object.keys(drafts).length;
        if (root.__tjHint) {
            hint.textContent = root.__tjHint;
        } else if (dirtyCount > 0) {
            hint.textContent = `수정 대기 중: ${dirtyCount}건 ([수정] 버튼을 누르면 저장됩니다)`;
        } else {
            hint.textContent = "표 칸을 더블클릭해 수정한 뒤 [수정]을 누르거나, 체크박스를 선택해 [삭제]할 수 있습니다.";
        }
        bar.appendChild(hint);

        const btnGrp = document.createElement("div");
        btnGrp.className = "tj-btn-group";

        const btnEdit = document.createElement("button");
        btnEdit.type = "button";
        btnEdit.className = "tj-btn" + (dirtyCount > 0 ? " tj-btn-primary" : "");
        btnEdit.textContent = "수정";
        btnEdit.addEventListener("click", () => {
            commitActiveEditor();
            const dirtyIds = Object.keys(drafts);
            if (dirtyIds.length === 0) {
                root.__tjHint = "수정할 칸을 더블클릭해 값을 바꾼 뒤 [수정] 버튼을 눌러주세요.";
                root.__tjHintWarn = true;
                render();
                return;
            }
            const editsPayload = [];
            dirtyIds.forEach((idStr) => {
                const row = baseRows.find((r) => String(r.id) === String(idStr));
                if (!row) return;
                editsPayload.push({
                    id: row.id,
                    buy_dt: String(getRowVal(row, "buy_dt") || ""),
                    sell_dt: String(getRowVal(row, "sell_dt") || ""),
                    name: String(getRowVal(row, "name") || ""),
                    code: String(getRowVal(row, "code") || ""),
                    orig_name: String(row.name || ""),
                    orig_code: String(row.code || ""),
                    strategy_mode: String(getRowVal(row, "strategy_mode") || ""),
                    shares: getRowVal(row, "shares"),
                    entry_price: getRowVal(row, "entry_price"),
                    exit_price: getRowVal(row, "exit_price"),
                    trading_cost: getRowVal(row, "trading_cost"),
                    commission: getRowVal(row, "commission"),
                    tax: getRowVal(row, "tax"),
                    exit_reason: String(getRowVal(row, "exit_reason") || ""),
                    notes: String(getRowVal(row, "notes") || ""),
                });
            });
            setTriggerValue("action", {
                type: "edit",
                nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 7),
                edits: editsPayload,
            });
        });

        const btnDel = document.createElement("button");
        btnDel.type = "button";
        btnDel.className = "tj-btn tj-btn-danger";
        btnDel.textContent = "삭제";
        btnDel.addEventListener("click", () => {
            commitActiveEditor();
            const delIds = Array.from(checkedSet);
            if (delIds.length === 0) {
                root.__tjHint = "삭제할 행의 No 앞 체크박스를 먼저 선택해 주세요.";
                root.__tjHintWarn = true;
                render();
                return;
            }
            setTriggerValue("action", {
                type: "delete",
                nonce: String(Date.now()) + "_" + Math.random().toString(36).slice(2, 7),
                ids: delIds,
            });
        });

        btnGrp.appendChild(btnEdit);
        btnGrp.appendChild(btnDel);
        bar.appendChild(btnGrp);
        root.appendChild(bar);
    }

    render();
}
"""

_TJ_TABLE_COMPONENT = None
if hasattr(st, "components") and hasattr(st.components, "v2") and hasattr(st.components.v2, "component"):
    try:
        _TJ_TABLE_COMPONENT = st.components.v2.component(
            "quantifi_trade_journal_editable_table",
            html=_TJ_TABLE_HTML,
            css=_TJ_TABLE_CSS,
            js=_TJ_TABLE_JS,
        )
    except Exception:
        _TJ_TABLE_COMPONENT = None


def build_trade_journal_table_payload(df_logged: pd.DataFrame) -> Dict[str, Any]:
    """Serializes logged user trades into the JSON payload for the editable v2 table."""
    rows: List[Dict[str, Any]] = []
    if df_logged is not None and not df_logged.empty:
        for idx, (_, r) in enumerate(df_logged.iterrows(), start=1):
            e_dt = f"{r['entry_date']} {r.get('entry_time', '')}".strip()
            xd = r.get("exit_date")
            xt = r.get("exit_time", "")
            s_dt = f"{xd} {xt}".strip() if pd.notna(xd) and str(xd).strip() else ""
            ret_v = r.get("return_pct")
            hold_v = r.get("hold_minutes")
            rows.append({
                "id": int(r["id"]),
                "no": idx,
                "buy_dt": e_dt,
                "sell_dt": s_dt,
                "name": str(r.get("name", "") or ""),
                "code": str(r.get("code", "") or ""),
                "strategy_mode": str(r.get("strategy_mode", "실시간 당일 단타") or "실시간 당일 단타"),
                "shares": int(r["shares"]) if pd.notna(r.get("shares")) else 1,
                "entry_price": int(round(float(r["entry_price"]))) if pd.notna(r.get("entry_price")) else 0,
                "exit_price": int(round(float(r["exit_price"]))) if pd.notna(r.get("exit_price")) else "",
                "return_disp": f"{float(ret_v):+.2f}%" if pd.notna(ret_v) else "-",
                "trading_cost": int(round(float(r["trading_cost"]))) if pd.notna(r.get("trading_cost")) else 0,
                "commission": int(round(float(r["commission"]))) if pd.notna(r.get("commission")) else 0,
                "tax": int(round(float(r["tax"]))) if pd.notna(r.get("tax")) else 0,
                "hold_disp": f"{int(hold_v):,}분" if pd.notna(hold_v) else "-",
                "exit_reason": str(r.get("exit_reason", "") or ""),
                "notes": str(r.get("notes", "") or "") if pd.notna(r.get("notes")) else "",
            })

    sig = "|".join(
        f"{x['id']}:{x['buy_dt']}:{x['sell_dt']}:{x['name']}:{x['code']}:{x['strategy_mode']}:{x['shares']}:{x['entry_price']}:{x['exit_price']}:{x['trading_cost']}:{x['commission']}:{x['tax']}:{x['exit_reason']}:{x['notes']}"
        for x in rows
    )
    return {
        "rows": rows,
        "sig": sig,
        "strategy_options": list(TRADE_STRATEGY_OPTIONS),
        "exit_reason_options": list(TRADE_EXIT_REASON_OPTIONS),
    }


def apply_v2_trade_edits(
    edits: List[Dict[str, Any]],
    enrich_indicators: bool = True,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Applies edit payloads emitted by the v2 editable trade table."""
    from src.database.models import DB_PATH
    from src.database.trade_journal import (
        update_user_trade,
        _parse_datetime_cell,
        _parse_number_cell,
    )
    from src.database.models import get_now_kst

    target_db = db_path or DB_PATH
    today_default = get_now_kst().strftime("%Y-%m-%d")
    updated: List[Dict[str, Any]] = []

    for item in edits or []:
        if not isinstance(item, dict) or item.get("id") is None:
            continue
        tid = int(item["id"])
        new_name = str(item.get("name", "") or "").strip()
        orig_name = str(item.get("orig_name", "") or "").strip()
        new_code = str(item.get("code", "") or "").strip()
        orig_code = str(item.get("orig_code", "") or "").strip()

        if new_name and new_name != orig_name:
            stock_q = new_name
        elif new_code and new_code != orig_code:
            stock_q = new_code
        else:
            stock_q = f"{new_name} ({new_code})" if (new_name and new_code) else (new_name or new_code)

        e_date, e_time = _parse_datetime_cell(item.get("buy_dt"), default_date=today_default, default_time="09:15")
        e_date = e_date or today_default
        e_time = e_time or "09:15"

        e_price = _parse_number_cell(item.get("entry_price"))
        if e_price is None or e_price <= 0:
            raise ValueError(f"기록 #{tid}의 매수가는 0보다 커야 합니다.")

        shares_num = _parse_number_cell(item.get("shares"))
        shares_int = max(1, int(round(shares_num))) if shares_num is not None else 1

        new_reason = str(item.get("exit_reason", "") or "").strip() or None
        x_price = _parse_number_cell(item.get("exit_price"))
        x_date, x_time = _parse_datetime_cell(item.get("sell_dt"), default_date=e_date, default_time="15:15")
        if new_reason == "보유중(미청산)" or x_price is None or x_price <= 0:
            x_date, x_time, x_price = None, None, None
        else:
            x_date = x_date or e_date
            x_time = x_time or "15:15"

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
            strategy_mode=str(item.get("strategy_mode", "") or "실시간 당일 단타"),
            exit_reason=new_reason,
            trading_cost=_parse_number_cell(item.get("trading_cost")),
            commission=_parse_number_cell(item.get("commission")),
            tax=_parse_number_cell(item.get("tax")),
            notes=str(item.get("notes", "") or ""),
            enrich_indicators=enrich_indicators,
            db_path=target_db,
        )
        if res:
            updated.append(res)

    return updated


def render_editable_trade_journal_table(
    df_logged: pd.DataFrame,
    key: str = "tj_editable_table_v2",
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Renders the pixel-perfect editable trade journal table via Streamlit Components v2.
    Returns `(action_payload, used_v2)`.
    `action_payload` is either None or `{"type": "edit", "nonce": ..., "edits": [...]}`
    or `{"type": "delete", "nonce": ..., "ids": [...]}`.
    """
    if _TJ_TABLE_COMPONENT is None:
        return None, False

    payload = build_trade_journal_table_payload(df_logged)
    res = _TJ_TABLE_COMPONENT(
        data=payload,
        key=key,
        width="stretch",
        height="content",
        on_action_change=lambda: None,
    )
    action = getattr(res, "action", None)
    if action is None and isinstance(res, dict):
        action = res.get("action")
    return (action if isinstance(action, dict) else None), True

"""
Bitcoin Top-Tier Macro & Quant Analyst Q&A Engine
-------------------------------------------------
Provides real-time quantitative, cycle-based, and HMM-regime-aware expert answers
for Bitcoin (BTC-USD / KRW) grounded in the live Bitcoin regime & cycle engine.
Supports Gemini API with a comprehensive built-in deterministic quant reasoning engine.
"""

import os
import re
import math
import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (ValueError, TypeError):
        return default


def _compute_rsi_14(prices: pd.Series) -> float:
    try:
        if prices is None or len(prices) < 15:
            return 50.0
        delta = prices.diff()
        gain = delta.clip(lower=0.0).rolling(window=14).mean()
        loss = (-delta.clip(upper=0.0)).rolling(window=14).mean()
        last_gain = _safe_float(gain.iloc[-1], 0.0)
        last_loss = _safe_float(loss.iloc[-1], 0.0)
        if last_loss <= 1e-12:
            return 100.0 if last_gain > 0 else 50.0
        rs = last_gain / last_loss
        return float(100.0 - (100.0 / (1.0 + rs)))
    except Exception:
        return 50.0


def _get_live_usdkrw_and_macro() -> Dict[str, Any]:
    try:
        from src.collectors.us_market import fetch_us_market_summary
        us_m = fetch_us_market_summary()
        if isinstance(us_m, dict):
            return us_m
    except Exception:
        pass
    return {
        "usdkrw_rate": 1350.0,
        "nasdaq_pct": 0.0,
        "sp500_pct": 0.0,
        "soxx_pct": 0.0,
        "vix": 18.0,
        "regime": "중립",
        "action_guide": "글로벌 거시 지표 혼조세",
    }


def build_btc_analyst_context(
    eval_df: pd.DataFrame,
    metrics: Dict[str, Any],
    proj: Dict[str, Any],
    us_macro: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Consolidates live Bitcoin price, moving averages, RSI(14), HMM regime,
    high-volatility crash false-Bull guard, cycle projection, OOS backtest metrics,
    and USD/KRW macro context into a unified analytical payload.
    """
    macro = us_macro if isinstance(us_macro, dict) else _get_live_usdkrw_and_macro()
    usdkrw = _safe_float(macro.get("usdkrw_rate"), 1350.0)
    if usdkrw < 900.0 or usdkrw > 2500.0:
        usdkrw = 1350.0

    prices = eval_df["price"].dropna() if (eval_df is not None and "price" in eval_df.columns) else pd.Series(dtype=float)
    latest_row = eval_df.iloc[-1] if (eval_df is not None and not eval_df.empty) else {}

    curr_price = _safe_float(proj.get("current_price"), _safe_float(latest_row.get("price") if hasattr(latest_row, "get") else 0.0))
    daily_chg_pct = _safe_float(latest_row.get("log_ret") if hasattr(latest_row, "get") else 0.0) * 100.0
    realized_vol_pct = _safe_float(proj.get("realized_vol_pct"), _safe_float(latest_row.get("realized_vol") if hasattr(latest_row, "get") else 0.35) * 100.0)
    trend_ratio_pct = _safe_float(latest_row.get("trend_ratio") if hasattr(latest_row, "get") else 0.0) * 100.0
    hmm_regime = int(_safe_float(proj.get("current_regime"), _safe_float(latest_row.get("regime") if hasattr(latest_row, "get") else 0)))

    sma_50 = _safe_float(prices.rolling(50).mean().iloc[-1], curr_price) if len(prices) >= 50 else curr_price
    sma_120 = _safe_float(prices.rolling(120).mean().iloc[-1], curr_price) if len(prices) >= 120 else curr_price
    sma_200 = _safe_float(proj.get("sma_200"), curr_price)
    sma_200w = _safe_float(proj.get("sma_200w"), sma_200 * 0.85)
    mayer = _safe_float(proj.get("mayer_multiple"), (curr_price / sma_200) if sma_200 > 0 else 1.0)
    rsi_14 = _compute_rsi_14(prices)

    ret_7d_pct = ((curr_price / _safe_float(prices.iloc[-8], curr_price)) - 1.0) * 100.0 if len(prices) >= 8 and _safe_float(prices.iloc[-8], 0.0) > 0 else 0.0
    ret_30d_pct = ((curr_price / _safe_float(prices.iloc[-31], curr_price)) - 1.0) * 100.0 if len(prices) >= 31 and _safe_float(prices.iloc[-31], 0.0) > 0 else 0.0
    recent_30d_low = _safe_float(prices.tail(30).min(), curr_price) if len(prices) > 0 else curr_price
    recent_30d_high = _safe_float(prices.tail(30).max(), curr_price) if len(prices) > 0 else curr_price

    # Detect 2-state Gaussian HMM high-volatility crash false-Bull trap:
    # When BTC crashes deeply below 200D SMA and 30D vol spikes, high-vol cluster can mislabel crash as Bull(1).
    is_vol_spike_false_bull = bool(
        hmm_regime == 1 and trend_ratio_pct <= -10.0 and realized_vol_pct >= 55.0
    )

    if is_vol_spike_false_bull:
        effective_regime_label = "급락 변동성 폭등 국면 (HMM 고변동성 Bull 착시 경고)"
        effective_is_bull = False
    elif hmm_regime == 1 and trend_ratio_pct >= -5.0:
        effective_regime_label = "상승 추세 확인 국면 (유효 BULL REGIME)"
        effective_is_bull = True
    elif hmm_regime == 1:
        effective_regime_label = "초기 반등 전환 탐색 (200일선 미회복, 조건부 BULL)"
        effective_is_bull = False
    else:
        effective_regime_label = "하락/조정 방어 국면 (BEAR REGIME)"
        effective_is_bull = False

    ath_price = _safe_float(proj.get("ath_price"), curr_price)
    dd_pct = _safe_float(proj.get("current_drawdown_pct"), 0.0)
    post_ath_min = _safe_float(proj.get("post_ath_min_price"), curr_price)
    days_since_ath = int(_safe_float(proj.get("days_since_ath"), 0))

    mayer_low = _safe_float(proj.get("mayer_band_low"), sma_200 * 0.75)
    mayer_high = _safe_float(proj.get("mayer_band_high"), sma_200 * 0.85)
    stress_floor_70 = ath_price * 0.30  # -70% from ATH (Cycle 3 MDD was -77.3%)
    stress_floor_68 = ath_price * 0.32  # -68% from ATH

    strat_m = metrics.get("Regime Switching Strategy (OOS)", {}) if isinstance(metrics, dict) else {}
    bnh_m = metrics.get("Buy and Hold (OOS)", {}) if isinstance(metrics, dict) else {}

    return {
        "current_date": str(proj.get("current_date") or ""),
        "current_price": curr_price,
        "current_price_krw": curr_price * usdkrw,
        "usdkrw_rate": usdkrw,
        "daily_chg_pct": daily_chg_pct,
        "ret_7d_pct": ret_7d_pct,
        "ret_30d_pct": ret_30d_pct,
        "realized_vol_pct": realized_vol_pct,
        "trend_ratio_pct": trend_ratio_pct,
        "mayer_multiple": mayer,
        "rsi_14": rsi_14,
        "sma_50": sma_50,
        "sma_120": sma_120,
        "sma_200": sma_200,
        "sma_200w": sma_200w,
        "recent_30d_low": recent_30d_low,
        "recent_30d_high": recent_30d_high,
        "ath_price": ath_price,
        "ath_date": str(proj.get("ath_date") or ""),
        "days_since_ath": days_since_ath,
        "current_drawdown_pct": dd_pct,
        "post_ath_min_price": post_ath_min,
        "post_ath_min_date": str(proj.get("post_ath_min_date") or ""),
        "post_ath_max_dd_pct": _safe_float(proj.get("post_ath_max_dd_pct"), dd_pct),
        "hmm_regime": hmm_regime,
        "is_vol_spike_false_bull": is_vol_spike_false_bull,
        "effective_regime_label": effective_regime_label,
        "effective_is_bull": effective_is_bull,
        "bottom_badge": str(proj.get("bottom_badge") or ""),
        "bottom_status": str(proj.get("bottom_status") or ""),
        "bottom_desc": str(proj.get("bottom_desc") or ""),
        "bottom_window_start": str(proj.get("bottom_window_start") or ""),
        "bottom_window_avg": str(proj.get("bottom_window_avg") or ""),
        "bottom_window_end": str(proj.get("bottom_window_end") or ""),
        "mayer_band_low": mayer_low,
        "mayer_band_high": mayer_high,
        "stress_floor_low": min(stress_floor_70, recent_30d_low * 0.88),
        "stress_floor_high": max(stress_floor_68, min(recent_30d_low, post_ath_min)),
        "stage1_date_str": str(proj.get("stage1_date_str") or ""),
        "stage1_badge": str(proj.get("stage1_badge") or ""),
        "next_halving": str(proj.get("next_halving") or "2028-04-19"),
        "parabolic_start_min": str(proj.get("parabolic_start_min") or ""),
        "parabolic_start_avg": str(proj.get("parabolic_start_avg") or ""),
        "parabolic_start_max": str(proj.get("parabolic_start_max") or ""),
        "peak_window_min": str(proj.get("peak_window_min") or ""),
        "peak_window_avg": str(proj.get("peak_window_avg") or ""),
        "peak_window_max": str(proj.get("peak_window_max") or ""),
        "target_conservative": _safe_float(proj.get("target_conservative"), ath_price * 1.45),
        "target_median": _safe_float(proj.get("target_median"), ath_price * 1.70),
        "target_optimistic": _safe_float(proj.get("target_optimistic"), ath_price * 1.95),
        "strat_cagr": str(strat_m.get("CAGR", "-")),
        "strat_mdd": str(strat_m.get("MDD", "-")),
        "strat_sharpe": str(strat_m.get("Sharpe", "-")),
        "bnh_cagr": str(bnh_m.get("CAGR", "-")),
        "bnh_mdd": str(bnh_m.get("MDD", "-")),
        "macro_regime": str(macro.get("regime", "중립")),
        "nasdaq_pct": _safe_float(macro.get("nasdaq_pct"), 0.0),
        "vix": _safe_float(macro.get("vix"), 18.0),
    }


def _fmt_usd_krw(usd: float, usdkrw: float) -> str:
    krw_man = (usd * usdkrw) / 10_000.0
    if krw_man >= 10_000.0:
        eok = krw_man / 10_000.0
        return f"\\${usd:,.0f} (약 {eok:.2f}억원)"
    return f"\\${usd:,.0f} (약 {krw_man:,.0f}만원)"


def _parse_btc_target_price_usd(question: str, usdkrw: float) -> Optional[float]:
    """Parses an explicit BTC target price in USD or KRW from a Korean question."""
    q = (question or "").replace(",", "").strip()
    if not q:
        return None

    # e.g., "10만달러", "15만불", "20만 달러"
    m_man_usd = re.search(r"(\d+(?:\.\d+)?)\s*만\s*(?:달러|불|usd|\$)", q, flags=re.IGNORECASE)
    if m_man_usd:
        return float(m_man_usd.group(1)) * 10_000.0

    # e.g., "$100000", "80000달러", "100000불"
    m_usd = re.search(r"(?:\$\s*(\d{4,7})|(\d{4,7})\s*(?:달러|불|usd))", q, flags=re.IGNORECASE)
    if m_usd:
        raw_v = m_usd.group(1) or m_usd.group(2)
        return float(raw_v)

    # e.g., "1억5천만원", "2억", "1.5억원"
    m_eok = re.search(r"(\d+(?:\.\d+)?)\s*억(?:\s*(\d+)\s*천)?", q)
    if m_eok:
        eok_v = float(m_eok.group(1)) * 100_000_000.0
        if m_eok.group(2):
            eok_v += float(m_eok.group(2)) * 10_000_000.0
        return eok_v / max(1000.0, usdkrw)

    # e.g., "8000만원", "9천만원"
    m_man_krw = re.search(r"(\d{3,5})\s*만\s*원?", q)
    if m_man_krw:
        return (float(m_man_krw.group(1)) * 10_000.0) / max(1000.0, usdkrw)

    return None


def _call_gemini_btc_expert(
    btc_ctx: Dict[str, Any],
    question: str,
    api_key: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    headers = {"Content-Type": "application/json"}
    models_to_try = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]

    false_bull_note = (
        "주의(필수 반영): 현재 HMM 원시 상태는 Bull(1)로 출력되지만, 가격이 200일선 아래로 크게 이탈한 상태에서 "
        "30일 변동성이 급등해 2-상태 가우시안 HMM의 고변동성 클러스터로 오분류된 착시(False Positive)입니다. "
        "절대로 이를 확정적 상승장 전환으로 오도하지 말고, 변동성 급등 투매 구간임을 명확히 경고하십시오."
        if btc_ctx["is_vol_spike_false_bull"]
        else f"HMM 유효 레짐 판정: {btc_ctx['effective_regime_label']}"
    )

    context_block = (
        f"[비트코인 실시간 퀀트·사이클 팩트시트 ({btc_ctx['current_date']} 종가 기준)]\n"
        f"- 현재가: ${btc_ctx['current_price']:,.2f} (환율 {btc_ctx['usdkrw_rate']:,.1f}원 기준 약 {btc_ctx['current_price_krw']/10000:,.0f}만원)\n"
        f"- 수익률: 1일 {btc_ctx['daily_chg_pct']:+.2f}% | 7일 {btc_ctx['ret_7d_pct']:+.2f}% | 30일 {btc_ctx['ret_30d_pct']:+.2f}%\n"
        f"- 직전 최고점(ATH): ${btc_ctx['ath_price']:,.0f} ({btc_ctx['ath_date']}, 경과 {btc_ctx['days_since_ath']}일, 고점 대비 {btc_ctx['current_drawdown_pct']:.1f}%)\n"
        f"- 고점 이후 최저점: ${btc_ctx['post_ath_min_price']:,.0f} ({btc_ctx['post_ath_min_date']}, 최대낙폭 {btc_ctx['post_ath_max_dd_pct']:.1f}%)\n"
        f"- 최근 30일 레인지: 저가 ${btc_ctx['recent_30d_low']:,.0f} ~ 고가 ${btc_ctx['recent_30d_high']:,.0f}\n"
        f"- 이동평균선: 50일선 ${btc_ctx['sma_50']:,.0f} | 120일선 ${btc_ctx['sma_120']:,.0f} | 200일선 ${btc_ctx['sma_200']:,.0f} | 200주선 ${btc_ctx['sma_200w']:,.0f}\n"
        f"- 밸류에이션·모멘텀: Mayer Multiple {btc_ctx['mayer_multiple']:.2f}x (200일선 괴리 {btc_ctx['trend_ratio_pct']:+.1f}%) | 30일 실현변동성 {btc_ctx['realized_vol_pct']:.1f}% | RSI(14) {btc_ctx['rsi_14']:.1f}\n"
        f"- {false_bull_note}\n"
        f"- 바닥 분석: {btc_ctx['bottom_badge']} | 통계적 바닥 창구 {btc_ctx['bottom_window_start']} ~ {btc_ctx['bottom_window_end']} | Mayer 바닥 밴드 ${btc_ctx['mayer_band_low']:,.0f} ~ ${btc_ctx['mayer_band_high']:,.0f}\n"
        f"- 차기 반감기 사이클: 제5차 반감기 {btc_ctx['next_halving']} | 본격 랠리 예상 {btc_ctx['parabolic_start_avg']} | 예상 정점 {btc_ctx['peak_window_avg']} (목표 밴드 보수 ${btc_ctx['target_conservative']:,.0f} / 중립 ${btc_ctx['target_median']:,.0f} / 낙관 ${btc_ctx['target_optimistic']:,.0f})\n"
        f"- OOS 워크포워드 성과: 전략 CAGR {btc_ctx['strat_cagr']} / MDD {btc_ctx['strat_mdd']} / Sharpe {btc_ctx['strat_sharpe']} (단순보유 MDD {btc_ctx['bnh_mdd']})\n"
        f"- 글로벌 매크로: {btc_ctx['macro_regime']} | 나스닥 {btc_ctx['nasdaq_pct']:+.2f}% | VIX {btc_ctx['vix']:.2f}\n"
    )

    hist_text = ""
    if chat_history:
        recent = chat_history[-3:]
        lines = []
        for h in recent:
            q_t = str(h.get("q", "")).strip()
            a_t = str(h.get("ans", "")).strip()[:250]
            if q_t:
                lines.append(f"Q: {q_t}\nA: {a_t}")
        if lines:
            hist_text = "[이전 대화 맥락]:\n" + "\n\n".join(lines) + "\n\n"

    system_prompt = (
        "당신은 글로벌 탑티어 디지털자산·거시경제·퀀트 리서치 헤드(Chief Bitcoin Strategist)입니다.\n"
        "제공된 비트코인 실시간 퀀트 팩트시트(가격, 원화 환산, 200일선/200주선, Mayer Multiple, RSI, 30일 실현변동성, HMM 레짐, 4년 반감기 사이클)를 "
        "근거로 사용자의 질문에 객관적이고 실전적인 최고 수준의 한국어 분석 답변을 제공하세요.\n"
        "[필수 규칙]:\n"
        "1. 반드시 맨 첫 줄에 '> **[수석 애널리스트 핵심 직답]**: [질문에 대한 명확한 결론 1~2문장]' 형식으로 직답하십시오.\n"
        "2. 가격을 제시할 때는 반드시 달러($)와 원화(만원/억원) 환산 수치를 병기하십시오.\n"
        "3. 바닥 여부·진입가·목표가 질문에는 추상적 표현 대신 구체적 분할 매수 가격대, 비중, 추세 확인 기준선(200일선 등), 리스크 방어선을 표 또는 항목으로 제시하십시오.\n"
        "4. 달러 기호($)가 마크다운 수식으로 깨지지 않도록 자연스럽게 표기하고 이모지는 절대 사용하지 마십시오."
    )

    prompt = f"{system_prompt}\n\n{context_block}\n{hist_text}[사용자 질문]: {question}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1500},
    }

    last_err = ""
    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=12)
            if resp.status_code == 200:
                data = resp.json()
                cands = data.get("candidates", [])
                if cands:
                    parts = cands[0].get("content", {}).get("parts", [])
                    if parts and parts[0].get("text"):
                        return parts[0]["text"].strip()
            last_err = f"status {resp.status_code}: {resp.text[:160]}"
        except Exception as e:
            last_err = str(e)
            continue

    raise RuntimeError(f"Gemini BTC API failed: {last_err}")


def _built_in_btc_expert_reasoning(
    btc_ctx: Dict[str, Any],
    question: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Deterministic top-tier Bitcoin quant reasoning engine grounded in live
    cycle projection, Mayer Multiple, 200D/200W SMA, RSI(14), volatility, and HMM regime.
    """
    q = (question or "").strip()
    q_low = q.lower()

    p = btc_ctx["current_price"]
    fx = btc_ctx["usdkrw_rate"]
    sma50 = btc_ctx["sma_50"]
    sma200 = btc_ctx["sma_200"]
    sma200w = btc_ctx["sma_200w"]
    mayer = btc_ctx["mayer_multiple"]
    vol = btc_ctx["realized_vol_pct"]
    trend = btc_ctx["trend_ratio_pct"]
    rsi = btc_ctx["rsi_14"]
    ath = btc_ctx["ath_price"]
    dd = btc_ctx["current_drawdown_pct"]
    days_ath = btc_ctx["days_since_ath"]
    post_min = btc_ctx["post_ath_min_price"]
    low30 = btc_ctx["recent_30d_low"]
    m_lo = btc_ctx["mayer_band_low"]
    m_hi = btc_ctx["mayer_band_high"]
    false_bull = btc_ctx["is_vol_spike_false_bull"]
    eff_bull = btc_ctx["effective_is_bull"]

    # Determine valuation tier
    if mayer <= 0.78 or dd <= -55.0 or p <= sma200w * 0.92:
        val_tier = "극단적 과매도·딥밸류 바닥 권역"
        val_short = "딥밸류 바닥 권역"
        is_deep_value = True
    elif mayer <= 0.92 or p <= sma200w * 1.05 or dd <= -40.0:
        val_tier = "장기 분할 축적(바닥 테스트) 구간"
        val_short = "바닥 축적 구간"
        is_deep_value = True
    elif mayer <= 1.35:
        val_tier = "중립·추세 회복 전환 구간"
        val_short = "중립 회복 구간"
        is_deep_value = False
    else:
        val_tier = "상승 과열·분할 익절 경계 구간"
        val_short = "과열 경계 구간"
        is_deep_value = False

    # Construct dynamic split-entry levels anchored around current price & structural supports
    anchor_low = min(low30, post_min)
    dip_support_1 = min(p * 0.92, anchor_low)
    dip_support_2 = max(ath * 0.28, min(dip_support_1 * 0.88, ath * 0.32))
    confirm_breakout = max(sma200, p * 1.03)

    # Intent routing
    is_hmm_q = any(k in q_low for k in ["hmm", "레짐", "bull", "bear", "변동성", "착시", "신호", "시그널", "오류", "왜"])
    is_target_q = any(k in q_low for k in ["가능", "도달", "갈까", "갈 수", "목표가", "정점", "전고점", "고점", "얼마까지", "10만", "20만", "1억", "2억", "3억"])
    is_risk_q = any(k in q_low for k in ["어디까지 빠", "폭락", "추가 하락", "손절", "리스크", "위험", "물렸", "버텨", "청산", "하방"])
    is_cycle_q = any(k in q_low for k in ["반감기", "사이클", "언제 오르", "상승장", "불장", "축적", "2027", "2028", "2029"])
    is_entry_q = any(k in q_low for k in ["바닥", "진입", "매수", "사도", "살까", "얼마에", "타이밍", "저점", "분할", "타점"])

    # 1. HMM / Regime / Volatility question
    if is_hmm_q and not is_target_q and not is_entry_q:
        if false_bull:
            direct = (
                f"현재 {_fmt_usd_krw(p, fx)}에서 표시된 **BULL REGIME은 진짜 상승 전환이 아니라, 200일선({ _fmt_usd_krw(sma200, fx) }) 대비 {trend:+.1f}% 이탈한 급락장에서 30일 변동성이 {vol:.1f}%로 폭등하며 2-상태 HMM이 고변동성 클러스터로 오분류한 착시 신호**입니다. "
                f"이 배지만 보고 전액 진입하지 마시고, 200일선 회복·안착과 변동성 진정(50% 이하)을 반드시 함께 확인하십시오."
            )
        elif eff_bull:
            direct = (
                f"현재 {_fmt_usd_krw(p, fx)}는 **200일선({ _fmt_usd_krw(sma200, fx) }, 괴리 {trend:+.1f}%) 상회 기반의 유효한 BULL REGIME(상승 추세)** 상태입니다. "
                f"실현 변동성 {vol:.1f}%·RSI {rsi:.1f} 범위에서 추세 추종 보유가 유효합니다."
            )
        else:
            direct = (
                f"현재 {_fmt_usd_krw(p, fx)}는 **BEAR REGIME(하락·조정 방어 국면)** 으로 판정 중이며, 200일선({ _fmt_usd_krw(sma200, fx) }) 대비 {trend:+.1f}%·30일 변동성 {vol:.1f}%입니다. "
                f"시스템 원칙상 200일선 안착 및 유효 Bull 전환 전까지는 현금 방어 또는 소액 분할 대응이 타당합니다."
            )

        body = f"""
**1. HMM 레짐 및 변동성 정밀 진단 ({btc_ctx['current_date']} 기준)**
- **모델 원시 판정 vs 실질 국면**: 원시 `{'BULL(1)' if btc_ctx['hmm_regime'] == 1 else 'BEAR(0)'}` → 실질 **{btc_ctx['effective_regime_label']}**
- **핵심 3대 피처 현황**: 일간 {btc_ctx['daily_chg_pct']:+.2f}% | 30일 실현변동성 **{vol:.1f}%** | 200일선 괴리율 **{trend:+.1f}%** (Mayer Multiple **{mayer:.2f}x**)
- **판정 해석**: 2-상태 가우시안 HMM은 역사적 고변동성 폭등장의 평균 수익률이 높아 고변동성 클러스터를 Bull로 태깅하는 특성이 있습니다. 따라서 **200일선 크게 하회({trend:+.1f}%) + 고변동성({vol:.1f}%)** 조합은 추세 상승이 아닌 투매·변동성 장세로 필터링해 읽어야 합니다.

**2. 진짜 상승장(유효 Bull) 전환 체크리스트**
- **1차 조건 (추세 회복)**: 일봉 종가 기준 50일선 **{_fmt_usd_krw(sma50, fx)}** 돌파 및 200일선 **{_fmt_usd_krw(sma200, fx)}** 안착
- **2차 조건 (변동성 안정)**: 30일 연율화 변동성이 **55% 이하**로 진정되며 저점이 높아지는(Higher Low) 구조 형성
- **OOS 워크포워드 검증 참고**: 레짐 스위칭 전략 MDD **{btc_ctx['strat_mdd']}** (단순보유 **{btc_ctx['bnh_mdd']}**)
"""
        return _wrap_btc_answer(direct, body, btc_ctx, chat_history)

    # 2. Target price / feasibility question
    if is_target_q:
        parsed_target = _parse_btc_target_price_usd(q, fx)
        if parsed_target and parsed_target > 0:
            req_pct = ((parsed_target / max(1.0, p)) - 1.0) * 100.0
            if parsed_target <= btc_ctx["target_conservative"]:
                feas_verdict = "충분히 달성 가능 (보수적 사이클 목표 밴드 이내)"
            elif parsed_target <= btc_ctx["target_median"]:
                feas_verdict = "중립 시나리오 기준 달성 가능 (2028~2029년 5차 반감기 사이클 기준)"
            elif parsed_target <= btc_ctx["target_optimistic"]:
                feas_verdict = "낙관 시나리오 조건부 가능 (강한 유동성·기관 자금 유입 전제)"
            else:
                feas_verdict = "단기·이번 사이클 기준 난이도 매우 높음 (보수적 접근 권장)"
            direct = (
                f"질문하신 목표가 **{_fmt_usd_krw(parsed_target, fx)}** (현재가 대비 **{req_pct:+.1f}%**)는 "
                f"비트코인 4년 반감기 사이클 모델 기준 **[{feas_verdict}]** 로 판정됩니다. "
                f"단기 급반등보다는 제5차 반감기({btc_ctx['next_halving']}) 이후 **2028년 4분기~2029년 4분기** 대세 상승 구간에서 검증될 가격대입니다."
            )
        else:
            direct = (
                f"차기 제5차 반감기({btc_ctx['next_halving']}) 사이클 기준 비트코인 예상 목표가 밴드는 "
                f"**보수 {_fmt_usd_krw(btc_ctx['target_conservative'], fx)} / 중립 {_fmt_usd_krw(btc_ctx['target_median'], fx)} / 낙관 {_fmt_usd_krw(btc_ctx['target_optimistic'], fx)}** 입니다. "
                f"현재가({_fmt_usd_krw(p, fx)}) 기준 중립 목표가까지 **+{((btc_ctx['target_median']/max(1.0,p))-1)*100:.0f}%** 상승 여력이 열려 있으나, 본격 정점은 **{btc_ctx['peak_window_avg']} 전후**로 추정됩니다."
            )

        body = f"""
**1. 사이클 목표가 밴드 및 상승 여력 (현재가 {_fmt_usd_krw(p, fx)} 기준)**

| 시나리오 | 예상 목표가 (USD / KRW) | 현재가 대비 기대수익 | 예상 도달 시점 |
| :--- | :--- | :---: | :--- |
| **단기 1차 회복 (200일선)** | {_fmt_usd_krw(sma200, fx)} | **{((sma200/max(1.0,p))-1)*100:+.1f}%** | 바닥 다지기 완료 후 |
| **전고점 탈환 (ATH)** | {_fmt_usd_krw(ath, fx)} | **{((ath/max(1.0,p))-1)*100:+.1f}%** | {btc_ctx['parabolic_start_avg']} 전후 |
| **차기 사이클 보수 목표** | {_fmt_usd_krw(btc_ctx['target_conservative'], fx)} | **{((btc_ctx['target_conservative']/max(1.0,p))-1)*100:+.1f}%** | {btc_ctx['peak_window_min']} ~ {btc_ctx['peak_window_max']} |
| **차기 사이클 중립 목표** | {_fmt_usd_krw(btc_ctx['target_median'], fx)} | **{((btc_ctx['target_median']/max(1.0,p))-1)*100:+.1f}%** | **{btc_ctx['peak_window_avg']}** 전후 |
| **차기 사이클 낙관 목표** | {_fmt_usd_krw(btc_ctx['target_optimistic'], fx)} | **{((btc_ctx['target_optimistic']/max(1.0,p))-1)*100:+.1f}%** | 유동성 확장기 정점 |

**2. 목표가 도달을 위한 필수 관문**
- **1차 관문**: 200주선 **{_fmt_usd_krw(sma200w, fx)}** 회복 및 200일선 **{_fmt_usd_krw(sma200, fx)}** 상회 안착
- **2차 관문**: 제5차 반감기(**{btc_ctx['next_halving']}**) 이후 공급 축소 효과가 누적되는 **{btc_ctx['parabolic_start_min']} ~ {btc_ctx['parabolic_start_max']}** 랠리 점화 확인
"""
        return _wrap_btc_answer(direct, body, btc_ctx, chat_history)

    # 3. Downside risk / stop-loss question
    if is_risk_q:
        direct = (
            f"현재 {_fmt_usd_krw(p, fx)}는 고점({_fmt_usd_krw(ath, fx)}) 대비 **{dd:.1f}%** 이미 깊은 조정이 진행된 구간이나, "
            f"단기 변동성({vol:.1f}%)이 높아 **1차 지지선 {_fmt_usd_krw(dip_support_1, fx)} 이탈 시 최대 {_fmt_usd_krw(dip_support_2, fx)} (역대 3차 사이클급 언더슈팅)** 까지 추가 하방 테스트 리스크가 남아 있습니다."
        )
        body = f"""
**1. 단계별 하방 지지선 및 스트레스 시나리오**
- **1차 단기 방어선 (최근 30일·고점 이후 저점)**: **{_fmt_usd_krw(anchor_low, fx)}**
- **2차 스트레스 바닥 (고점 대비 -68% ~ -70% 구간)**: **{_fmt_usd_krw(dip_support_2, fx)}**
- **극단 위기 시나리오 (역대 3차 사이클 -77.3% MDD 대입)**: **{_fmt_usd_krw(ath * 0.227, fx)}**

**2. 포지션 리스크 관리 원칙**
- **레버리지·신용 절대 금지**: 30일 연율화 변동성 **{vol:.1f}%** 구간에서는 장중 10~15% 급등락(휩소)만으로 강제 청산 위험이 큽니다. 현물 분할 대응만 권장합니다.
- **기보유자 대응**: 이미 딥밸류 구간(Mayer **{mayer:.2f}x**, RSI **{rsi:.1f}**)에서 패닉 투매에 동참하기보다, 현금 비중을 유지하며 **{_fmt_usd_krw(dip_support_1, fx)}** 지지 여부 또는 **200일선({_fmt_usd_krw(sma200, fx)})** 회복 시 평단 관리 전략이 유리합니다.
"""
        return _wrap_btc_answer(direct, body, btc_ctx, chat_history)

    # 4. Halving / cycle timeline question
    if is_cycle_q:
        direct = (
            f"비트코인 4년 반감기 사이클 기준 현재는 직전 고점({btc_ctx['ath_date']}) 후 **{days_ath}일** 경과로 **[{btc_ctx['bottom_badge']}]** 단계이며, "
            f"1단계 점진적 축적기는 **{btc_ctx['stage1_date_str']}**, 본격 대세 폭등 랠리는 제5차 반감기({btc_ctx['next_halving']}) 후 약 5~6개월 뒤인 **{btc_ctx['parabolic_start_avg']} 전후**로 모델링됩니다."
        )
        body = f"""
**1. 4년 반감기 로드맵 (현재 시황 동적 연동)**
- **통계적 바닥 창구 (고점 후 364~411일)**: `{btc_ctx['bottom_window_start']} ~ {btc_ctx['bottom_window_end']}` (현재 **{days_ath}일 경과**)
- **1단계 점진적 축적·회복기**: **{btc_ctx['stage1_date_str']}** (200일선 **{_fmt_usd_krw(sma200, fx)}** 안착 및 유효 Bull 전환 시점)
- **제5차 반감기 예정일**: **{btc_ctx['next_halving']}**
- **2단계 본격 폭등 랠리 점화**: **{btc_ctx['parabolic_start_min']} ~ {btc_ctx['parabolic_start_max']}** (평균 {btc_ctx['parabolic_start_avg']})
- **차기 사이클 정점 예상**: **{btc_ctx['peak_window_min']} ~ {btc_ctx['peak_window_max']}** (평균 {btc_ctx['peak_window_avg']}, 중립 목표가 **{_fmt_usd_krw(btc_ctx['target_median'], fx)}**)

**2. 사이클 투자 핵심 전략**
- 반감기 직전 1년~1년 반 구간(바닥 다지기 → 1단계 축적기)이 위험 대비 보상(R/R)이 가장 우수한 매집 창구입니다.
- 단, 한 번에 전액 매수하기보다 **가격 지지대(분할 매집) + 추세 회복(200일선 안착)** 두 축으로 시기를 분산하는 것이 정석입니다.
"""
        return _wrap_btc_answer(direct, body, btc_ctx, chat_history)

    # 5. Bottom / Entry timing / Split-buy price ladder (Default & primary intent)
    if is_deep_value and not eff_bull:
        bull_warn = (
            " 특히 현재 화면의 BULL REGIME은 급락 변동성 폭등에 따른 HMM 고변동성 착시이므로 추세 전환으로 오해해 몰빵해서는 안 되며,"
            if false_bull else " 다만 아직 유효한 상승 추세 전환(200일선 안착)이 확정되지 않았으므로,"
        )
        direct = (
            f"현재가 **{_fmt_usd_krw(p, fx)}** (고점 대비 **{dd:.1f}%**, Mayer **{mayer:.2f}x**)는 **{val_tier}** 으로, "
            f"장기 관점의 **1차 분할 매집(총 예정 자금의 20~30%)을 시작할 수 있는 바닥 권역**입니다.{bull_warn} "
            f"나머지 70~80%는 하방 재테스트(**{_fmt_usd_krw(dip_support_1, fx)} ~ {_fmt_usd_krw(dip_support_2, fx)}**)와 **200일선({_fmt_usd_krw(sma200, fx)}) 안착 확인** 시점으로 나눠 진입하십시오."
        )
    elif eff_bull:
        direct = (
            f"현재가 **{_fmt_usd_krw(p, fx)}** 는 **유효한 상승 추세(200일선 대비 {trend:+.1f}%)** 가 가동 중이며 {val_short}에 위치합니다. "
            f"추격 일괄 매수보다 **50일선({_fmt_usd_krw(sma50, fx)}) 및 200일선({_fmt_usd_krw(sma200, fx)}) 눌림목 분할 진입**이 손익비 측면에서 유리합니다."
        )
    else:
        direct = (
            f"현재가 **{_fmt_usd_krw(p, fx)}** 는 **{val_tier}** (Mayer **{mayer:.2f}x**, 고점 대비 **{dd:.1f}%**)으로, "
            f"지금 당장 전액 진입하기보다는 **200주선({_fmt_usd_krw(sma200w, fx)}) ~ Mayer 바닥 밴드({_fmt_usd_krw(m_lo, fx)}~{_fmt_usd_krw(m_hi, fx)})** 분할 대기 또는 **200일선({_fmt_usd_krw(sma200, fx)}) 안착 확인** 후 진입을 권장합니다."
        )

    false_bull_callout = (
        f"\n- **HMM 신호 핵심 주의**: 현재 30일 실현변동성(**{vol:.1f}%**) 폭등으로 2-상태 HMM이 고변동성 클러스터를 `BULL`로 오분류하고 있습니다. 실제 추세는 200일선 대비 **{trend:+.1f}%** 하회 상태이므로 현금 비중을 반드시 남기고 분할 접근해야 합니다."
        if false_bull else
        f"\n- **현재 레짐 상태**: **{btc_ctx['effective_regime_label']}** (30일 변동성 **{vol:.1f}%**, 200일선 괴리 **{trend:+.1f}%**, RSI(14) **{rsi:.1f}**)"
    )

    body = f"""
**1. 비트코인 현재 위치 및 바닥 진단 ({btc_ctx['current_date']} 기준)**
- **가격 & 낙폭**: **{_fmt_usd_krw(p, fx)}** (직전 고점 {_fmt_usd_krw(ath, fx)} 대비 **{dd:.1f}%**, 30일 수익률 **{btc_ctx['ret_30d_pct']:+.1f}%**)
- **밸류에이션 & 사이클**: Mayer Multiple **{mayer:.2f}x** | 고점 후 **{days_ath}일 경과** (`{btc_ctx['bottom_badge']}` · 통계적 바닥 창구 `{btc_ctx['bottom_window_start']}~{btc_ctx['bottom_window_end']}`){false_bull_callout}

**2. 실전 분할 진입 가격표 (USD / 원화 환산)**

| 진입 단계 | 기준 가격대 (USD / KRW) | 권장 비중 | 진입 근거 및 조건 |
| :--- | :--- | :---: | :--- |
| **1차 바닥 정찰 매집** | **{_fmt_usd_krw(p if is_deep_value else sma200w, fx)}** | **20~30%** | {'현재 딥밸류 과매도 바닥 권역 선제 분할 진입' if is_deep_value else '200주 이동평균선 장기 지지대 테스트 진입'} |
| **2차 투매 추가 매집** | **{_fmt_usd_krw(dip_support_1, fx)}** | **25~30%** | 최근 저점·이중 바닥(Double Bottom) 재테스트 시 |
| **3차 극단 언더슈팅 대기** | **{_fmt_usd_krw(dip_support_2, fx)}** | **20%** | 고점 대비 -68~-70% 패닉 투매 시 최종 저가 매집 |
| **추세 확인 본진 투입** | **{_fmt_usd_krw(confirm_breakout, fx)} 안착** | **25~35%** | **200일선 회복·안착 + 변동성 진정(유효 Bull 전환)** 확인 시 |

**3. 리스크 관리 및 중장기 시나리오**
- **현물 분할 원칙**: 변동성 **{vol:.1f}%** 구간에서는 레버리지 없이 현물 분할 매집만 유효합니다.
- **차기 사이클 기대 목표**: 제5차 반감기(**{btc_ctx['next_halving']}**) 이후 **{btc_ctx['peak_window_avg']}** 전후 중립 목표가 **{_fmt_usd_krw(btc_ctx['target_median'], fx)}** (보수 {_fmt_usd_krw(btc_ctx['target_conservative'], fx)} ~ 낙관 {_fmt_usd_krw(btc_ctx['target_optimistic'], fx)}).
"""
    return _wrap_btc_answer(direct, body, btc_ctx, chat_history)


def _wrap_btc_answer(
    direct: str,
    body: str,
    btc_ctx: Dict[str, Any],
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    macro_line = (
        f"\n**4. 글로벌 매크로 연동 점검 ({btc_ctx['macro_regime']} 국면)**\n"
        f"- 전일 나스닥 **{btc_ctx['nasdaq_pct']:+.2f}%** | 공포지수(VIX) **{btc_ctx['vix']:.2f}** | 원/달러 환율 **{btc_ctx['usdkrw_rate']:,.1f}원**\n"
        f"- 원화(업비트/빗썸) 투자자는 달러 가격 외 **환율 변동 및 김치프리미엄**을 함께 체크하여 분할 매집 단가를 관리하십시오.\n"
        f"\n*(※ 비트코인 4년 반감기 사이클·Mayer Multiple·200주선·HMM 레짐 엔진 실시간 수치 기반 분석이며, 최종 투자 책임은 본인에게 있습니다.)*"
    )
    ans = f"> **[수석 애널리스트 핵심 직답]**: {direct}\n\n{body.strip()}\n{macro_line}"
    if chat_history and len(chat_history) > 0:
        last_q = str(chat_history[-1].get("q", "")).strip()
        if last_q:
            ans = f"> **[직전 질문 연계 심화 분석]** 이전 질의('{last_q}') 맥락을 이어서 최신 수치 기준으로 답변합니다.\n\n" + ans
    return ans


def generate_btc_expert_answer(
    btc_ctx: Dict[str, Any],
    question: str,
    api_key: Optional[str] = None,
    chat_history: Optional[List[Dict[str, str]]] = None,
    use_ai: Optional[bool] = None,
) -> str:
    """
    Main entry point for Bitcoin Top-Tier Analyst Q&A.
    `use_ai`:
      - False: Pure built-in Bitcoin quant formula & cycle engine (skip Gemini API).
      - True: Prefer Gemini AI analysis (falls back to built-in engine with notice if key is missing/failed).
      - None: Auto (uses Gemini API if configured, otherwise built-in quant engine).
    """
    if use_ai is False:
        return _built_in_btc_expert_reasoning(btc_ctx, question, chat_history=chat_history)

    key = api_key if api_key is not None else (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    if key is None:
        try:
            import streamlit as st
            key = st.secrets.get("GEMINI_API_KEY") or st.secrets.get("GOOGLE_API_KEY")
        except Exception:
            key = None

    if key and len(str(key).strip()) > 10:
        try:
            return _call_gemini_btc_expert(btc_ctx, question, str(key).strip(), chat_history=chat_history)
        except Exception as e:
            logger.warning(f"Gemini BTC expert call failed, using built-in engine: {e}")

    ai_missing_note = (
        "\n\n*(※ 현재 'AI 활용 분석' 모드가 선택되었으나 `GEMINI_API_KEY`가 미설정되어 내장 비트코인 퀀트 공식 엔진으로 대체 답변했습니다. "
        "Streamlit Cloud `Settings > Secrets`에 `GEMINI_API_KEY`를 등록하면 외부 AI 분석이 즉시 활성화됩니다.)*"
        if use_ai is True else ""
    )

    return _built_in_btc_expert_reasoning(btc_ctx, question, chat_history=chat_history) + ai_missing_note

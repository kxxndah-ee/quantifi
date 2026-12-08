"""
Unit tests verifying Screener vs Q&A ranking consistency and multi-stock
intraday expected upside comparison.
"""

import os
import unittest
from datetime import datetime
import numpy as np
import pandas as pd

from src.core.high_winrate_strategies import (
    evaluate_intraday_daytrade_candidate,
    evaluate_closing_bet_candidate,
)
from src.core.quant_analyst import (
    rank_stocks_for_intraday_upside,
    generate_quant_expert_answer,
)


class TestMultiSelectUpsideConsistency(unittest.TestCase):
    def test_daytrade_scores_are_differentiated_not_flat(self):
        """Two normal daytrade stocks with different support/volume must get distinct scores."""
        dates = pd.date_range("2026-10-01", periods=40, freq="B")
        base_prices = np.linspace(20000, 22000, 40)

        # Stock A: High candle support (close=high), huge volume (5x), wide headroom (+5% from open)
        df_a = pd.DataFrame({
            "Open": base_prices * 0.99,
            "High": base_prices * 1.01,
            "Low": base_prices * 0.98,
            "Close": base_prices,
            "Volume": 100000,
        }, index=dates)
        df_a.iloc[-1, df_a.columns.get_loc("Open")] = 22000
        df_a.iloc[-1, df_a.columns.get_loc("High")] = 23150
        df_a.iloc[-1, df_a.columns.get_loc("Low")] = 21950
        df_a.iloc[-1, df_a.columns.get_loc("Close")] = 23100
        df_a.iloc[-1, df_a.columns.get_loc("Volume")] = 3500000

        # Stock B: Weaker candle support (upper wick), smaller volume, smaller value
        df_b = df_a.copy()
        df_b.iloc[-1, df_b.columns.get_loc("Open")] = 22000
        df_b.iloc[-1, df_b.columns.get_loc("High")] = 24000
        df_b.iloc[-1, df_b.columns.get_loc("Low")] = 21950
        df_b.iloc[-1, df_b.columns.get_loc("Close")] = 23050  # support ~53%
        df_b.iloc[-1, df_b.columns.get_loc("Volume")] = 1000000

        res_a = evaluate_intraday_daytrade_candidate(df_a, min_today_val_krw=20_000_000_000, min_intraday_gain=3.0, max_intraday_gain=9.0)
        res_b = evaluate_intraday_daytrade_candidate(df_b, min_today_val_krw=20_000_000_000, min_intraday_gain=3.0, max_intraday_gain=9.0)

        self.assertIsNotNone(res_a)
        self.assertIsNotNone(res_b)
        self.assertGreater(res_a["score"], res_b["score"])

    def test_closing_bet_scores_are_differentiated(self):
        dates = pd.date_range("2026-10-01", periods=40, freq="B")
        base_prices = np.linspace(20000, 22000, 40)
        df_strong = pd.DataFrame({
            "Open": base_prices * 0.99,
            "High": base_prices * 1.01,
            "Low": base_prices * 0.98,
            "Close": base_prices,
            "Volume": 100000,
        }, index=dates)
        df_strong.iloc[-1, df_strong.columns.get_loc("Open")] = 22000
        df_strong.iloc[-1, df_strong.columns.get_loc("High")] = 24200
        df_strong.iloc[-1, df_strong.columns.get_loc("Low")] = 21950
        df_strong.iloc[-1, df_strong.columns.get_loc("Close")] = 24150
        df_strong.iloc[-1, df_strong.columns.get_loc("Volume")] = 2500000

        df_mild = df_strong.copy()
        df_mild.iloc[-1, df_mild.columns.get_loc("High")] = 23400
        df_mild.iloc[-1, df_mild.columns.get_loc("Close")] = 23000
        df_mild.iloc[-1, df_mild.columns.get_loc("Volume")] = 1400000

        r1 = evaluate_closing_bet_candidate(df_strong, min_today_val_krw=30_000_000_000)
        r2 = evaluate_closing_bet_candidate(df_mild, min_today_val_krw=30_000_000_000)
        self.assertIsNotNone(r1)
        self.assertIsNotNone(r2)
        self.assertGreater(r1["score"], r2["score"])

    def test_unified_ranking_and_qa_winner_match(self):
        """Screener multi-select ranking and Q&A comparative report must pick the exact same #1 winner."""
        s1 = {
            "code": "111111",
            "name": "알파주도주",
            "market": "KOSDAQ",
            "sector": "로봇/AI",
            "close": 25000.0,
            "open": 23800.0,
            "high": 25100.0,
            "low": 23700.0,
            "prev_close": 23500.0,
            "change_pct": 6.38,
            "volume": 3000000,
            "score": 94.5,
            "label": "강세(당일단타)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 4.2,
            "rsi": 61.0,
            "ma_status": "이평 정배열",
            "breakdown": {"rsi_val": 61.0, "vol_ratio": 4.2, "ma_status": "이평 정배열", "bb_pct": 0.78},
        }
        s2 = {
            "code": "222222",
            "name": "과열근접주",
            "market": "KOSPI",
            "sector": "전기/전자",
            "close": 50000.0,
            "open": 46000.0,
            "high": 50500.0,
            "low": 45500.0,
            "prev_close": 39200.0,
            "change_pct": 27.55,  # almost at +30% limit ceiling -> tiny remaining room!
            "volume": 800000,
            "score": 90.0,
            "label": "강세(당일단타)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 1.8,
            "rsi": 79.0,
            "ma_status": "단기 과열",
            "breakdown": {"rsi_val": 79.0, "vol_ratio": 1.8, "ma_status": "단기 과열", "bb_pct": 0.98},
        }
        s3 = {
            "code": "333333",
            "name": "보통반등주",
            "market": "KOSPI",
            "sector": "자동차",
            "close": 15000.0,
            "open": 14800.0,
            "high": 15600.0,
            "low": 14700.0,
            "prev_close": 14600.0,
            "change_pct": 2.74,
            "volume": 500000,
            "score": 83.0,
            "label": "강세(당일단타)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 1.1,
            "rsi": 52.0,
            "ma_status": "이평 혼조",
            "breakdown": {"rsi_val": 52.0, "vol_ratio": 1.1, "ma_status": "이평 혼조", "bb_pct": 0.55},
        }

        q = "선택 종목 중 당일 현시각 이후 가장 많이 오를 것으로 예상되는 종목은?"
        fixed_dt = datetime(2026, 12, 3, 10, 30)
        ranked = rank_stocks_for_intraday_upside([s2, s3, s1], question=q, current_dt=fixed_dt)
        self.assertEqual(ranked[0]["code"], "111111")
        self.assertEqual(ranked[0]["rank"], 1)
        self.assertEqual(ranked[0]["target_metric_unit"], "%")
        self.assertGreater(ranked[0]["expected_upside_pct"], ranked[1]["expected_upside_pct"])

        qa_ans = generate_quant_expert_answer(ranked[0]["raw_stock"], q, compare_stocks=[s2, s3, s1])
        self.assertIn("알파주도주 (111111)", qa_ans)
        self.assertIn("당일 예상 상승률 (현시각 이후)", qa_ans)
        self.assertIn("종합 상승 가능성 우위 점수", qa_ans)
        self.assertIn("1위 판정", qa_ans)

    def test_mirae_vs_axgate_high_pinning_leader_beats_upper_wick(self):
        """High-pinning marubozu leader (95.6% support) must beat heavy upper-wick stock (58.2% support) in both upside & composite."""
        mirae = {
            "code": "100790",
            "name": "미래에셋벤처투자",
            "market": "KOSDAQ",
            "sector": "금융/지주",
            "close": 22825.0,
            "prev_close": 19320.0,
            "open": 19289.0,
            "high": 22990.0,
            "low": 19289.0,
            "change_pct": 18.14,
            "volume": 3540000,
            "score": 97.0,
            "label": "초강세(급등주도)",
            "strategy_tag": "당일단타 (초급등 주도)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 1.21,
            "rsi": 73.2,
            "ma_status": "단기골든 (5>20)",
            "breakdown": {"rsi_val": 73.2, "vol_ratio": 1.21, "ma_status": "단기골든 (5>20)", "bb_pct": 0.96},
        }
        axgate = {
            "code": "356680",
            "name": "엑스게이트",
            "market": "KOSDAQ",
            "sector": "소프트웨어/IT",
            "close": 22350.0,
            "prev_close": 19900.0,
            "open": 21300.0,
            "high": 23600.0,
            "low": 20600.0,
            "change_pct": 12.31,
            "volume": 7280000,
            "score": 89.5,
            "label": "강세(당일단타)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 2.49,
            "rsi": 74.9,
            "ma_status": "단기골든 (5>20)",
            "breakdown": {"rsi_val": 74.9, "vol_ratio": 2.49, "ma_status": "단기골든 (5>20)", "bb_pct": 0.95},
        }
        dt = datetime(2026, 12, 3, 10, 10)
        r_comp = rank_stocks_for_intraday_upside([mirae, axgate], question="미래에셋벤처투자와 엑스게이트 비교해줘", current_dt=dt)
        r_up = rank_stocks_for_intraday_upside([mirae, axgate], question="현시각 이후 예상 상승률이 가장 높은 종목은?", current_dt=dt)

        self.assertEqual(r_comp[0]["code"], "100790")
        self.assertEqual(r_up[0]["code"], "100790")
        self.assertGreater(r_up[0]["expected_upside_pct"], r_up[1]["expected_upside_pct"])

    def test_daytrade_screener_candidate_no_chase_contradiction_in_qa(self):
        """Verified Screener Daytrade +5% candidate must not receive contradictory 'avoid chase / weak liquidity' in Q&A."""
        dt_stock = {
            "code": "123456",
            "name": "단타주도주",
            "market": "KOSDAQ",
            "sector": "로봇/AI",
            "close": 24000.0,
            "prev_close": 21900.0,
            "open": 22300.0,
            "high": 24200.0,
            "low": 22200.0,
            "change_pct": 9.59,
            "volume": 2500000,
            "est_trading_val_krw": 60_000_000_000.0,
            "score": 92.5,
            "label": "강세(당일단타)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 3.4,
            "rsi": 66.0,
            "ma_status": "장중 수급폭발 돌파",
            "breakdown": {"rsi_val": 66.0, "vol_ratio": 3.4, "ma_status": "장중 수급폭발 돌파", "bb_pct": 0.82},
            "indicators": {"ma20": 24500.0, "drawdown20": -5.0},
        }
        ans_buy = generate_quant_expert_answer(dt_stock, "지금 사도 되나요?")
        self.assertIn("당일단타 돌파 유효", ans_buy)
        self.assertNotIn("20일선 이탈", ans_buy)
        self.assertNotIn("무리한 추격매수를 지양", ans_buy)

        ans_general = generate_quant_expert_answer(dt_stock, "오늘 흐름 어떨까요?")
        self.assertIn("상방 모멘텀 우위", ans_general)
        self.assertNotIn("무리한 추격매수를 지양", ans_general)

    def test_app_screener_multi_select_and_sync_wiring(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()

        self.assertIn('"당일 예상 상승률 높은 순"', content)
        self.assertIn('st.session_state["sc_sort_sel"] = "당일 예상 상승률 높은 순"', content)
        self.assertIn('st.session_state["sc_timing_sel"] = "장중 실시간 (09:10~14:30) 당일단타 후보"', content)
        self.assertIn('by=["expected_upside_pct", "score", "afternoon_score", "candle_support_pct", "vol_ratio"]', content)
        self.assertNotIn("복수 선택 종목 — 현시각 이후 상승전망 자동 비교", content)
        desired_sec = content[content.index("desired_cols = ["):content.index("valid_cols = [c for c in desired_cols")]
        self.assertLess(desired_sec.index('"close"'), desired_sec.index('"expected_upside_pct"'))
        grid_cfg_sec = content[content.index('key="screener_result_grid"') - 2200:content.index('key="screener_result_grid"')]
        self.assertIn('"market": _sc_text_col("시장", "small", "center")', grid_cfg_sec)
        self.assertIn('"code": _sc_text_col("코드", "small", "center")', grid_cfg_sec)
        self.assertIn('"expected_upside_pct": st.column_config.NumberColumn("예상 상승률"', grid_cfg_sec)
        self.assertIn('"change_pct": st.column_config.NumberColumn("현재가"', grid_cfg_sec)
        self.assertIn('"open_pct": st.column_config.NumberColumn("시가"', grid_cfg_sec)
        self.assertIn('"high_pct": st.column_config.NumberColumn("고가"', grid_cfg_sec)
        self.assertIn('"low_pct": st.column_config.NumberColumn("저가"', grid_cfg_sec)
        self.assertNotIn("예상 상승률(%)", grid_cfg_sec)
        self.assertNotIn("현재가(%)", grid_cfg_sec)
        self.assertNotIn("시가(%)", grid_cfg_sec)
        self.assertNotIn("고가(%)", grid_cfg_sec)
        self.assertNotIn("저가(%)", grid_cfg_sec)
        self.assertIn('for _sc_key in ("screened_display_df", "screened_results_df", "screener_results"):', content)
        self.assertIn('st.session_state["screened_display_df"] = df_sc_disp', content)
        self.assertIn("df_live_bar = pd.DataFrame", content)

    def test_get_stock_factsheet_payload_syncs_from_screened_results_df(self):
        """Q&A payload must synchronize live Screener score/price/rsi/ma_status so Screener and Q&A rankings match 100%."""
        from unittest.mock import patch
        import pandas as pd
        import app
        from src.core.quant_analyst import calculate_intraday_dynamic_upside

        sc_df = pd.DataFrame(
            [
                {
                    "code": "042000",
                    "name": "카페24",
                    "score": 89.9,
                    "label": "강세(당일단타)",
                    "strategy_tag": "당일단타 (당일 +5%)",
                    "close": 19410.0,
                    "open": 18840.0,
                    "high": 19510.0,
                    "low": 17560.0,
                    "prev_close": 17030.0,
                    "change_pct": 13.98,
                    "vol_ratio": 1.89,
                    "rsi": 66.8,
                    "ma_status": "단기골든 (5>20)",
                    "tp_pct": 5.0,
                    "sl_pct": 2.5,
                    "volume": 580000,
                },
                {
                    "code": "290270",
                    "name": "휴네시온",
                    "score": 97.0,
                    "label": "초강세(급등주도)",
                    "strategy_tag": "당일단타 (당일 +5%)",
                    "close": 3955.0,
                    "open": 3580.0,
                    "high": 4320.0,
                    "low": 3550.0,
                    "prev_close": 3325.0,
                    "change_pct": 18.95,
                    "vol_ratio": 10.19,
                    "rsi": 83.5,
                    "ma_status": "단기골든 (5>20)",
                    "tp_pct": 5.0,
                    "sl_pct": 2.5,
                    "volume": 2700000,
                },
            ]
        )
        stale_base_cafe24 = {
            "code": "042000",
            "name": "카페24",
            "score": 41.2,
            "label": "약세",
            "strategy_tag": "일반 기술적 진단",
            "close": 19300.0,
            "open": 18840.0,
            "high": 19510.0,
            "low": 17560.0,
            "prev_close": 17030.0,
            "change_pct": 13.33,
            "vol_ratio": 1.89,
            "rsi": 55.0,
            "ma_status": "역배열",
            "tp_pct": 3.0,
            "sl_pct": 2.0,
            "volume": 500000,
            "breakdown": {"rsi_val": 55.0, "vol_ratio": 1.89, "ma_status": "역배열"},
        }
        stale_base_hunesion = {
            "code": "290270",
            "name": "휴네시온",
            "score": 97.0,
            "label": "초강세(급등주도)",
            "strategy_tag": "당일단타 (당일 +5%)",
            "close": 3980.0,
            "open": 3580.0,
            "high": 4320.0,
            "low": 3550.0,
            "prev_close": 3325.0,
            "change_pct": 19.70,
            "vol_ratio": 10.19,
            "rsi": 83.5,
            "ma_status": "단기골든 (5>20)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "volume": 2700000,
            "breakdown": {"rsi_val": 83.5, "vol_ratio": 10.19, "ma_status": "단기골든 (5>20)"},
        }

        def fake_cached(c):
            return stale_base_cafe24 if c == "042000" else stale_base_hunesion

        with patch.object(app, "_get_stock_factsheet_payload_cached", side_effect=fake_cached), \
             patch.dict(app.st.session_state, {"screened_display_df": sc_df}, clear=False):
            p_cafe = app.get_stock_factsheet_payload("042000")
            p_hune = app.get_stock_factsheet_payload("290270")

        self.assertAlmostEqual(p_cafe["score"], 89.9, places=1)
        self.assertEqual(p_cafe["label"], "강세(당일단타)")
        self.assertAlmostEqual(p_cafe["close"], 19410.0, places=1)
        self.assertAlmostEqual(p_cafe["breakdown"]["rsi_val"], 66.8, places=1)
        self.assertEqual(p_cafe["breakdown"]["ma_status"], "단기골든 (5>20)")

        dt_now = datetime(2026, 12, 8, 9, 34, 0)
        sc_upside_cafe = calculate_intraday_dynamic_upside(sc_df.iloc[0].to_dict(), current_dt=dt_now)["room"]
        sc_upside_hune = calculate_intraday_dynamic_upside(sc_df.iloc[1].to_dict(), current_dt=dt_now)["room"]
        ranked = rank_stocks_for_intraday_upside([p_cafe, p_hune], question="카페24, 휴네시온 중 현시각 이후 더 많이 오를 종목", current_dt=dt_now)

        # High-volume (+10.19x) post-open rally leader 휴네시온 must beat excessive-gap (+10.63%) low-vol (1.89x) 카페24
        # in BOTH Screener and Q&A with identical expected upside figures.
        self.assertGreater(sc_upside_hune, sc_upside_cafe)
        self.assertEqual(ranked[0]["code"], "290270")
        self.assertAlmostEqual(ranked[0]["expected_upside_pct"], sc_upside_hune, places=1)
        self.assertAlmostEqual(ranked[1]["expected_upside_pct"], sc_upside_cafe, places=1)


if __name__ == "__main__":
    unittest.main()

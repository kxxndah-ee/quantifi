import os
import unittest
import numpy as np
import pandas as pd

from src.backtest.btc_regime import CycleProjectionEngine, PerformanceEvaluator
from src.core.btc_analyst import (
    build_btc_analyst_context,
    generate_btc_expert_answer,
    _parse_btc_target_price_usd,
)


def _make_crash_false_bull_df() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=450, freq="D")
    prices = np.linspace(80000.0, 124753.0, 200).tolist()
    prices += np.linspace(124000.0, 72000.0, 200).tolist()
    prices += np.linspace(71000.0, 47678.0, 50).tolist()
    s = pd.Series(prices, index=dates)
    df = pd.DataFrame({"price": s, "volume": 3e10})
    df["log_ret"] = np.log(df["price"] / df["price"].shift(1)).fillna(0.0)
    df["realized_vol"] = 0.40
    df.iloc[-10:, df.columns.get_loc("realized_vol")] = 0.84
    sma200 = df["price"].rolling(200).mean()
    df["trend_ratio"] = ((df["price"] - sma200) / sma200).fillna(0.0)
    df["regime"] = 0.0
    df.iloc[-1, df.columns.get_loc("regime")] = 1.0  # Simulated HMM high-vol crash false Bull
    return df


class TestBitcoinTopTierAnalyst(unittest.TestCase):
    def setUp(self):
        self.df = _make_crash_false_bull_df()
        self.metrics, self.eval_df = PerformanceEvaluator.evaluate(self.df)
        self.proj = CycleProjectionEngine.calculate(self.eval_df)
        self.macro = {
            "usdkrw_rate": 1320.0,
            "nasdaq_pct": 0.45,
            "vix": 17.5,
            "regime": "중립",
        }
        self.ctx = build_btc_analyst_context(self.eval_df, self.metrics, self.proj, us_macro=self.macro)

    def test_detects_vol_spike_false_bull_in_deep_crash(self):
        self.assertEqual(self.ctx["hmm_regime"], 1)
        self.assertLess(self.ctx["trend_ratio_pct"], -10.0)
        self.assertGreaterEqual(self.ctx["realized_vol_pct"], 55.0)
        self.assertTrue(self.ctx["is_vol_spike_false_bull"])
        self.assertFalse(self.ctx["effective_is_bull"])

    def test_bottom_and_entry_answer_includes_usd_krw_and_false_bull_warning(self):
        ans = generate_btc_expert_answer(
            self.ctx,
            "지금 바닥이라고 보고 진입해도 될까? 얼마에 사면 돼?",
            api_key="",
        )
        self.assertIn("수석 애널리스트 핵심 직답", ans)
        self.assertIn("47,678", ans)
        self.assertIn("만원", ans)
        self.assertIn("고변동성 착시", ans)
        self.assertIn("분할", ans)

    def test_hmm_verification_answer_explains_false_bull_trap(self):
        ans = generate_btc_expert_answer(
            self.ctx,
            "왜 bull regime으로 뜨는데?",
            api_key="",
        )
        self.assertIn("수석 애널리스트 핵심 직답", ans)
        self.assertIn("착시", ans)
        self.assertIn("200일선", ans)

    def test_target_price_parser_and_feasibility_answer(self):
        self.assertAlmostEqual(_parse_btc_target_price_usd("10만달러 가능할까?", 1320.0), 100000.0)
        self.assertAlmostEqual(_parse_btc_target_price_usd("$150,000 도달 가능?", 1320.0), 150000.0)
        self.assertAlmostEqual(_parse_btc_target_price_usd("2억원 갈 수 있을까?", 1320.0), 200_000_000.0 / 1320.0)

        ans = generate_btc_expert_answer(
            self.ctx,
            "비트코인 20만달러 가능할까?",
            api_key="",
        )
        self.assertIn("수석 애널리스트 핵심 직답", ans)
        self.assertIn("200,000", ans)
        self.assertIn("반감기", ans)

    def test_downside_risk_and_cycle_timeline_answers(self):
        ans_risk = generate_btc_expert_answer(self.ctx, "어디까지 빠질까? 손절해야 돼?", api_key="")
        self.assertIn("지지선", ans_risk)
        self.assertIn("레버리지", ans_risk)

        ans_cycle = generate_btc_expert_answer(self.ctx, "다음 반감기 상승장은 언제 시작해?", api_key="")
        self.assertIn("2028-04-19", ans_cycle)
        self.assertIn("정점", ans_cycle)

    def test_app_wires_btc_top_tier_qa_into_btc_tab(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("[비트코인 탑티어 애널리스트 Q&A]", content)
        self.assertIn("from src.core.btc_analyst import build_btc_analyst_context, generate_btc_expert_answer", content)
        self.assertIn("btc_qa_custom_form", content)
        self.assertIn('key="pc_btc_top_split"', content)
        self.assertIn('key="pc_btc_left_pane"', content)
        self.assertIn('key="pc_btc_qa_pane"', content)
        self.assertIn("padding-bottom:10px; margin-bottom:2px;", content)

    def test_incremental_btc_fetch_only_requests_recent_delta(self):
        from unittest.mock import patch
        from src.backtest.btc_regime import DataPipeline

        dates = pd.date_range("2024-01-01", periods=600, freq="D")
        cached_df = pd.DataFrame({"price": 50000.0, "volume": 1e9}, index=dates)
        new_dates = pd.date_range(dates[-1] - pd.Timedelta(days=2), periods=6, freq="D")
        delta_df = pd.DataFrame({"price": 52000.0, "volume": 2e9}, index=new_dates)

        captured_starts = []

        def fake_download(ticker, start_date):
            captured_starts.append(start_date)
            return delta_df

        with patch("src.backtest.btc_regime.os.path.exists", return_value=True), \
             patch("src.backtest.btc_regime.pd.read_parquet", return_value=cached_df), \
             patch.object(DataPipeline, "_download_btc_range", side_effect=fake_download), \
             patch("pandas.DataFrame.to_parquet"):
            merged = DataPipeline.fetch_btc_data("BTC-USD", start_date="2014-01-01", force_online=True)

        self.assertEqual(len(captured_starts), 1)
        expected_delta_start = (dates[-1] - pd.Timedelta(days=5)).strftime("%Y-%m-%d")
        self.assertEqual(captured_starts[0], expected_delta_start)
        self.assertEqual(len(merged), 603)
        self.assertEqual(float(merged.iloc[-1]["price"]), 52000.0)


if __name__ == "__main__":
    unittest.main()

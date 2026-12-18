import os
import unittest

from src.core.quant_analyst import (
    extract_all_stocks_from_query,
    extract_stock_and_question_from_query,
    generate_quant_expert_answer,
)


class TestQAMultiStockComparison(unittest.TestCase):
    def test_extract_all_stocks_handles_particles_glued_vs_spaces_and_aliases(self):
        cases = [
            ("삼성전자랑 SK하이닉스 비교해줘", ["005930", "000660"]),
            ("삼성전자하고 SK하이닉스 비교해줘", ["005930", "000660"]),
            ("SK하고 테스 비교해줘", ["034730", "095610"]),
            ("SK랑 테스 비교해줘", ["034730", "095610"]),
            ("SK와 테스 중 뭐가 더 좋아?", ["034730", "095610"]),
            ("SK와 테스중에 뭐가 나아?", ["034730", "095610"]),
            ("SK와 테스중에서 뭐 살까?", ["034730", "095610"]),
            ("SK보다 테스가 나아?", ["034730", "095610"]),
            ("테스하고 브이엠 비교", ["095610", "089970"]),
            ("브이엠vs테스", ["089970", "095610"]),
            ("SKvs테스", ["034730", "095610"]),
            ("테스랑브이엠", ["095610", "089970"]),
            ("SK와테스중에 뭐가 나아?", ["034730", "095610"]),
            ("두산하고 한화 비교", ["000150", "000880"]),
            ("두산하고한화 비교", ["000150", "000880"]),
            ("삼성전자vsSK하이닉스", ["005930", "000660"]),
            ("SK 하이닉스 vs 삼성전자", ["000660", "005930"]),
            ("삼성 전자 vs SK 하이닉스", ["005930", "000660"]),
            ("LG 에너지솔루션 vs 삼성 SDI", ["373220", "006400"]),
            ("현대차 기아 비교해줘", ["005380", "000270"]),
            ("기아하고 현대차 비교", ["000270", "005380"]),
            ("현대자동차랑 기아차 비교", ["005380", "000270"]),
            ("엘지엔솔이랑 삼성SDI 비교", ["373220", "006400"]),
            ("HLBvs알테오젠", ["028300", "196170"]),
            ("알테오젠vsHLB", ["196170", "028300"]),
            ("삼성전자vsLG에너지솔루션", ["005930", "373220"]),
            ("LG에너지솔루션vsSK이노베이션", ["373220", "096770"]),
            ("NAVERvs카카오", ["035420", "035720"]),
            ("카카오vsNAVER", ["035720", "035420"]),
            ("삼성전자vsLG전자", ["005930", "066570"]),
            ("한화비전vsLK삼양", ["489790", "225190"]),
            ("한화오션vsHD현대중공업", ["042660", "329180"]),
            ("한화오션이랑 현대중공업 비교", ["042660", "329180"]),
            ("신한지주vsKB금융", ["055550", "105560"]),
            ("삼성SDIvsLG화학", ["006400", "051910"]),
            ("삼전하고 하닉 비교", ["005930", "000660"]),
            ("삼성화재랑 DB손해보험 비교", ["000810", "005830"]),
            ("한국전력이랑 두산에너빌리티 비교", ["015760", "034020"]),
            ("LIG넥스원이랑 한화에어로스페이스 비교", ["079550", "012450"]),
            ("엔씨소프트랑 크래프톤 비교", ["036570", "259960"]),
            ("에스엠이랑 JYP 비교", ["041510", "035900"]),
            ("와이지랑 하이브 비교", ["122870", "352820"]),
            ("삼성SDS랑 카카오 비교", ["018260", "035720"]),
            ("CJCGV랑 JYP 비교", ["079160", "035900"]),
        ]
        for query, expected_codes in cases:
            with self.subTest(query=query):
                matched = extract_all_stocks_from_query(query)
                got_codes = [m["code"] for m in matched]
                self.assertEqual(got_codes, expected_codes, f"Query: {query} -> {matched}")

    def test_spaceless_guard_does_not_merge_two_separate_stocks(self):
        matched = extract_all_stocks_from_query("코스맥스 엔비티 비교해줘")
        got_codes = [m["code"] for m in matched]
        self.assertEqual(len(got_codes), 2, f"Expected 2 separate stocks, got {matched}")

    def test_implicit_comparison_uses_active_stock_when_comparing_one_new_stock(self):
        # User is viewing 엑시콘 (092870) and asks to compare with 네오셈 (253590)
        parsed = extract_stock_and_question_from_query(
            "네오셈이랑 비교해줘",
            current_code="092870",
            has_active_stock=True,
        )
        self.assertTrue(parsed["is_comparative"])
        self.assertEqual(parsed["matched_by"], "multi")
        self.assertEqual(parsed["codes"], ["092870", "253590"])

        # Without active stock, should NOT invent a comparison with default_code
        parsed_no_ctx = extract_stock_and_question_from_query(
            "네오셈이랑 비교해줘",
            current_code="092870",
            has_active_stock=False,
        )
        self.assertFalse(parsed_no_ctx["is_comparative"])
        self.assertEqual(parsed_no_ctx["codes"], ["253590"])

        # With an unrecognized 2nd company name, should NOT silently substitute active stock
        parsed_unrec = extract_stock_and_question_from_query(
            "쿠팡이랑 네오셈 비교해줘",
            current_code="092870",
            has_active_stock=True,
        )
        self.assertFalse(parsed_unrec["is_comparative"])
        self.assertEqual(parsed_unrec["codes"], ["253590"])

    def test_generate_quant_expert_answer_compares_both_stocks(self):
        s1 = {
            "code": "005380",
            "name": "현대자동차",
            "market": "KOSPI",
            "sector": "자동차/부품",
            "close": 240000.0,
            "prev_close": 232000.0,
            "open": 234000.0,
            "high": 242000.0,
            "low": 233000.0,
            "change_pct": 3.45,
            "volume": 900000,
            "score": 82.5,
            "label": "강세",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 1.8,
            "rsi": 62.0,
            "ma_status": "정배열",
            "breakdown": {"rsi_val": 62.0, "vol_ratio": 1.8, "ma_status": "정배열"},
        }
        s2 = {
            "code": "000270",
            "name": "기아",
            "market": "KOSPI",
            "sector": "자동차/부품",
            "close": 110000.0,
            "prev_close": 107000.0,
            "open": 108000.0,
            "high": 111000.0,
            "low": 107500.0,
            "change_pct": 2.80,
            "volume": 1200000,
            "score": 78.0,
            "label": "강세",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 1.4,
            "rsi": 58.0,
            "ma_status": "정배열",
            "breakdown": {"rsi_val": 58.0, "vol_ratio": 1.4, "ma_status": "정배열"},
        }
        ans = generate_quant_expert_answer(
            s1,
            "현대차랑 기아 비교해줘",
            api_key="",
            compare_stocks=[s1, s2],
        )
        self.assertIn("복합 비교 판정", ans)
        self.assertIn("현대자동차", ans)
        self.assertIn("기아", ans)
        self.assertIn("핵심 비교 팩터", ans)

    def test_app_passes_has_active_stock_and_preserves_compared_codes(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("has_active_stock=_has_active_qa_stock", content)
        self.assertIn("_target_codes_to_store = list(dict.fromkeys([resolved_code] + matched_codes))", content)
        self.assertIn('key="btn_qa_engine_quant"', content)
        self.assertIn('key="btn_qa_engine_ai"', content)
        self.assertIn('key="btn_btc_qa_engine_quant"', content)
        self.assertIn('key="btn_btc_qa_engine_ai"', content)
        self.assertIn("sync_screener_selection_to_qa_state(", content)
        self.assertIn("_SCREENER_MULTI_UPSIDE_Q", content)

    def test_screener_multi_select_sync_sets_upside_comparison_question(self):
        import ast

        app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            src = f.read()

        tree = ast.parse(src)
        ns = {"Any": object, "List": list}
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name) and t.id == "_SCREENER_MULTI_UPSIDE_Q":
                        exec(compile(ast.Module(body=[node], type_ignores=[]), app_path, "exec"), ns)
            elif isinstance(node, ast.FunctionDef) and node.name == "sync_screener_selection_to_qa_state":
                exec(compile(ast.Module(body=[node], type_ignores=[]), app_path, "exec"), ns)

        sync_fn = ns["sync_screener_selection_to_qa_state"]
        multi_q = ns["_SCREENER_MULTI_UPSIDE_Q"]
        self.assertIn("현시각 이후", multi_q)
        self.assertIn("상승률", multi_q)

        state = {}
        # 1) Select 1 stock -> single-stock mode
        self.assertTrue(sync_fn(state, ["005930"]))
        self.assertEqual(state["qa_console_target_code"], "005930")
        self.assertEqual(state["qa_compared_codes"], [])
        self.assertEqual(state["qa_active_q_005930"], "upside")
        self.assertTrue(state["qa_has_active_result"])

        # 2) Select 2 stocks -> multi-stock comparison with highest upside question
        state["qa_active_ans_005930"] = "stale single answer"
        self.assertTrue(sync_fn(state, ["000660", "005930"]))
        self.assertEqual(state["qa_console_target_code"], "000660")
        self.assertEqual(state["qa_compared_codes"], ["000660", "005930"])
        self.assertEqual(state["qa_active_q_000660"], multi_q)
        self.assertEqual(state["qa_active_q_005930"], multi_q)
        self.assertNotIn("qa_active_ans_005930", state)
        self.assertTrue(state["qa_has_active_result"])

        # 3) Same 2 stocks on next rerun -> idempotent (does NOT wipe cached answer or card switch)
        state["qa_active_ans_000660"] = "computed multi answer"
        state["qa_console_target_code"] = "005930"
        self.assertFalse(sync_fn(state, ["000660", "005930"]))
        self.assertEqual(state["qa_active_ans_000660"], "computed multi answer")
        self.assertEqual(state["qa_console_target_code"], "005930")

        # 4) Add a 3rd stock -> updates comparison to all 3 stocks
        self.assertTrue(sync_fn(state, ["000660", "005930", "035420"]))
        self.assertEqual(state["qa_compared_codes"], ["000660", "005930", "035420"])
        self.assertNotIn("qa_active_ans_000660", state)
        self.assertEqual(state["qa_active_q_035420"], multi_q)

        # 5) Back down to 1 stock -> resets to single-stock upside
        self.assertTrue(sync_fn(state, ["000660"]))
        self.assertEqual(state["qa_compared_codes"], [])
        self.assertEqual(state["qa_active_q_000660"], "upside")

        # 6) Unselect all -> clears sync signature without wiping qa_has_active_result
        self.assertFalse(sync_fn(state, []))
        self.assertEqual(state["_pc_last_synced_sc_sig"], ())
        self.assertTrue(state["qa_has_active_result"])

    def test_multi_stock_upside_answer_for_screener_selection(self):
        s_high = {
            "code": "290270",
            "name": "휴네시온",
            "market": "KOSDAQ",
            "sector": "소프트웨어",
            "close": 3955.0,
            "prev_close": 3325.0,
            "open": 3580.0,
            "high": 4320.0,
            "low": 3550.0,
            "change_pct": 18.95,
            "open_pct": 7.67,
            "high_pct": 29.92,
            "low_pct": 6.77,
            "volume": 3000000,
            "score": 97.0,
            "label": "초강세(급등주도)",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 10.2,
            "rsi": 72.0,
            "ma_status": "정배열",
            "breakdown": {"rsi_val": 72.0, "vol_ratio": 10.2, "ma_status": "정배열"},
        }
        s_low = {
            "code": "042000",
            "name": "카페24",
            "market": "KOSDAQ",
            "sector": "소프트웨어",
            "close": 19410.0,
            "prev_close": 17030.0,
            "open": 18840.0,
            "high": 19510.0,
            "low": 17560.0,
            "change_pct": 13.98,
            "open_pct": 10.63,
            "high_pct": 14.56,
            "low_pct": 3.11,
            "volume": 600000,
            "score": 80.0,
            "label": "강세(당일단타)",
            "tp_pct": 3.0,
            "sl_pct": 2.0,
            "vol_ratio": 1.9,
            "rsi": 66.0,
            "ma_status": "단기골든",
            "breakdown": {"rsi_val": 66.0, "vol_ratio": 1.9, "ma_status": "단기골든"},
        }
        ans = generate_quant_expert_answer(
            s_high,
            "선택 종목 중 현시각 이후 가장 상승률이 높은 종목은?",
            compare_stocks=[s_high, s_low],
            use_ai=False,
        )
        self.assertIn("선택 종목 중 당일 현시각 이후 가장 많이 오를 것으로 예상되는 1위 종목", ans)
        self.assertIn("휴네시온", ans)
        self.assertIn("카페24", ans)
        self.assertIn("당일 예상 상승률 (현시각 이후)", ans)

    def test_abbreviated_and_fuzzy_stock_name_resolution(self):
        # '삼기에너지솔루션' (missing trailing '즈') must resolve to 삼기에너지솔루션즈 (419050), NOT 삼성전자 (005930)
        r1 = extract_stock_and_question_from_query("삼기에너지솔루션", current_code="005930", has_active_stock=True)
        self.assertEqual(r1["code"], "419050")
        self.assertTrue(r1["is_stock_only"])

        r2 = extract_stock_and_question_from_query("삼기에너지솔루션 분석해줘", current_code="005930", has_active_stock=True)
        self.assertEqual(r2["code"], "419050")

        r3 = extract_stock_and_question_from_query("삼기 에너지솔루션", current_code="005930", has_active_stock=True)
        self.assertEqual(r3["code"], "419050")

        # 1-char typo '삼진에너지솔루션' -> fuzzy corrects to 삼기에너지솔루션즈 (419050)
        r4 = extract_stock_and_question_from_query("삼진에너지솔루션", current_code="005930", has_active_stock=True)
        self.assertEqual(r4["code"], "419050")

        # Truly nonexistent standalone company name must return unrecognized, NOT silently fall back to 삼성전자
        r5 = extract_stock_and_question_from_query("완전없는가짜회사", current_code="005930", has_active_stock=True)
        self.assertEqual(r5["matched_by"], "unrecognized")

        # Generic 1-word follow-up keeps current active stock context
        r6 = extract_stock_and_question_from_query("목표가", current_code="005930", has_active_stock=True)
        self.assertEqual(r6["matched_by"], "context")
        self.assertEqual(r6["code"], "005930")

    def test_qa_use_ai_toggle_behavior(self):
        from unittest.mock import patch
        s1 = {
            "code": "000660",
            "name": "SK하이닉스",
            "market": "KOSPI",
            "sector": "반도체",
            "close": 180000.0,
            "prev_close": 192000.0,
            "open": 182000.0,
            "high": 184000.0,
            "low": 178500.0,
            "change_pct": -6.25,
            "volume": 5000000,
            "score": 62.0,
            "label": "중립",
            "tp_pct": 5.0,
            "sl_pct": 2.5,
            "vol_ratio": 2.1,
            "rsi": 38.0,
            "ma_status": "단기 조정",
            "breakdown": {"rsi_val": 38.0, "vol_ratio": 2.1, "ma_status": "단기 조정"},
        }
        # use_ai=False must never call Gemini even when api_key is passed
        with patch("src.core.quant_analyst._call_gemini_quant_expert") as mock_gem:
            ans_quant = generate_quant_expert_answer(
                s1, "내일 반등할까?", api_key="FAKE_KEY_1234567890", use_ai=False
            )
            mock_gem.assert_not_called()
            self.assertIn("SK하이닉스", ans_quant)
            self.assertNotIn("GEMINI_API_KEY", ans_quant)

        # use_ai=True without key falls back cleanly with helpful notice
        ans_ai_nokey = generate_quant_expert_answer(
            s1, "내일 반등할까?", api_key="", use_ai=True
        )
        self.assertIn("GEMINI_API_KEY", ans_ai_nokey)


if __name__ == "__main__":
    unittest.main()

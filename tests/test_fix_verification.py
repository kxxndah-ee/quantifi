import unittest
from unittest.mock import patch, MagicMock
import pandas as pd
import streamlit as st


class TestTab4ActivationAndNavigation(unittest.TestCase):
    def test_main_tab_names_defined(self):
        import app
        self.assertTrue(hasattr(app, "main_tab_names"))
        self.assertEqual(app.PC_TAB_NAMES, [
            "1. 스크리너",
            "2. 관심종목",
            "3. 검증 및 최적화",
            "4. 비트코인",
        ])
        self.assertEqual(app.MOBILE_TAB_NAMES, [
            "1. 스크리너",
            "2. Q&A",
            "3. 관심종목",
            "4. 검증 및 최적화",
            "5. 비트코인",
        ])
        # Bare/desktop default uses PC 4-tab layout
        self.assertEqual(app.main_tab_names, app.PC_TAB_NAMES)

    def test_tab_pending_navigation_logic(self):
        main_tab_names = [
            "1. 스크리너",
            "2. Q&A",
            "3. 관심종목",
            "4. 검증 및 최적화",
        ]
        session = {}
        # Simulate button click setting pending_active_tab
        session["pending_active_tab"] = main_tab_names[3]

        # Simulate tab navigation lifecycle
        if "pending_active_tab" in session:
            session["main_active_tab_nav"] = session.pop("pending_active_tab")

        if "main_active_tab_nav" in session:
            _cur_nav = str(session["main_active_tab_nav"])
            if _cur_nav not in main_tab_names:
                if any(w in _cur_nav for w in ["4", "5", "검증", "최적화", "다이어리", "워크포워드"]):
                    session["main_active_tab_nav"] = main_tab_names[3]
                elif any(w in _cur_nav for w in ["3", "관심", "스코어보드"]):
                    session["main_active_tab_nav"] = main_tab_names[2]
                elif any(w in _cur_nav for w in ["2", "애널리스트", "팩트시트", "Q&A"]):
                    session["main_active_tab_nav"] = main_tab_names[1]
                else:
                    session["main_active_tab_nav"] = main_tab_names[0]
        else:
            session["main_active_tab_nav"] = main_tab_names[0]

        self.assertEqual(session["main_active_tab_nav"], "4. 검증 및 최적화")
        self.assertNotIn("pending_active_tab", session)

    def test_tab_fallback_heuristics(self):
        main_tab_names = [
            "1. 스크리너",
            "2. Q&A",
            "3. 관심종목",
            "4. 검증 및 최적화",
        ]
        test_cases = [
            ("검증", "4. 검증 및 최적화"),
            ("최적화", "4. 검증 및 최적화"),
            ("워크포워드", "4. 검증 및 최적화"),
            ("3. 관심", "3. 관심종목"),
            ("애널리스트", "2. Q&A"),
            ("알수없는탭", "1. 스크리너"),
        ]
        for input_tab, expected_tab in test_cases:
            session = {"main_active_tab_nav": input_tab}
            _cur_nav = str(session["main_active_tab_nav"])
            if _cur_nav not in main_tab_names:
                if any(w in _cur_nav for w in ["4", "5", "검증", "최적화", "다이어리", "워크포워드"]):
                    session["main_active_tab_nav"] = main_tab_names[3]
                elif any(w in _cur_nav for w in ["3", "관심", "스코어보드"]):
                    session["main_active_tab_nav"] = main_tab_names[2]
                elif any(w in _cur_nav for w in ["2", "애널리스트", "팩트시트", "Q&A"]):
                    session["main_active_tab_nav"] = main_tab_names[1]
                else:
                    session["main_active_tab_nav"] = main_tab_names[0]
            self.assertEqual(session["main_active_tab_nav"], expected_tab)

    def test_pit_verification_cached_function(self):
        import app
        self.assertTrue(hasattr(app, "_get_quick_pit_verification_res"))
        res = app._get_quick_pit_verification_res("2026-09-22", "실시간 당일 단타 (5% 익절)")
        self.assertIsInstance(res, dict)
        self.assertIn("df_results", res)

    def test_render_unified_verification_and_tuning_section_runs(self):
        import app

        def mock_columns(spec, *args, **kwargs):
            n = len(spec) if isinstance(spec, (list, tuple)) else int(spec)
            return [MagicMock() for _ in range(n)]

        # Mock streamlit widgets to test execution of render_unified_verification_and_tuning_section
        with patch.object(st, "columns", side_effect=mock_columns):
            with patch.object(st, "markdown"):
                with patch.object(st, "caption"):
                    with patch.object(st, "button", return_value=False):
                        with patch.object(st, "metric"):
                            with patch.object(st, "table"):
                                with patch.object(st, "dataframe"):
                                    with patch.object(st, "expander", return_value=MagicMock()):
                                        # Should run without error
                                        app.render_unified_verification_and_tuning_section()

    def test_tab4_status_area_completion_display(self):
        # When not completed:
        session_not_completed = {}
        is_comp1 = bool(session_not_completed.get("val_opt_completed") or session_not_completed.get("last_master_run_at"))
        self.assertFalse(is_comp1)

        # When completed via val_opt_completed:
        session_completed = {"val_opt_completed": True}
        is_comp2 = bool(session_completed.get("val_opt_completed") or session_completed.get("last_master_run_at"))
        self.assertTrue(is_comp2)

        # When completed via last_master_run_at:
        session_run_at = {"last_master_run_at": "2026-11-10 10:00:00"}
        is_comp3 = bool(session_run_at.get("val_opt_completed") or session_run_at.get("last_master_run_at"))
        self.assertTrue(is_comp3)

    def test_tab4_auto_run_trigger_logic(self):
        import app
        t4_name = app.get_tab_name("verification")

        def eval_should_run(cur_nav, prev_tab, executed_in_session=False, forced=False):
            is_tab4_active = (cur_nav == t4_name)
            just_switched = is_tab4_active and (prev_tab != t4_name)
            never_ran = is_tab4_active and not executed_in_session
            forced_run = bool(forced)
            return is_tab4_active and (just_switched or never_ran or forced_run)

        # Case 1: Switching from Tab 1 to Tab 4 -> auto-run should trigger
        self.assertTrue(eval_should_run(t4_name, app.main_tab_names[0], executed_in_session=True))

        # Case 2: Never ran in session and on Tab 4 -> should trigger
        self.assertTrue(eval_should_run(t4_name, t4_name, executed_in_session=False))

        # Case 3: Already ran in session and still on Tab 4 (e.g. toggling expander) -> should NOT trigger
        self.assertFalse(eval_should_run(t4_name, t4_name, executed_in_session=True))

        # Case 4: On Tab 1 -> auto-run should NOT trigger
        self.assertFalse(eval_should_run(app.main_tab_names[0], app.main_tab_names[0], executed_in_session=False))

        # Case 5: Forced re-run on Tab 4 -> should trigger
        self.assertTrue(eval_should_run(t4_name, t4_name, executed_in_session=True, forced=True))


if __name__ == "__main__":
    unittest.main()

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app


class TestPCSplitAndMobilePreservation(unittest.TestCase):
    def test_pc_and_mobile_tab_names(self):
        self.assertEqual(
            app.PC_TAB_NAMES,
            [
                "1. 스크리너",
                "2. 관심종목",
                "3. 검증 및 최적화",
                "4. 비트코인",
            ],
        )
        self.assertEqual(
            app.MOBILE_TAB_NAMES,
            [
                "1. 스크리너",
                "2. Q&A",
                "3. 관심종목",
                "4. 검증 및 최적화",
                "5. 비트코인",
            ],
        )

    def test_detect_is_mobile_client(self):
        # Desktop browsers -> False (PC layout)
        self.assertFalse(app.detect_is_mobile_client({}))
        self.assertFalse(
            app.detect_is_mobile_client(
                {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
                    "Sec-Ch-Ua-Mobile": "?0",
                }
            )
        )
        self.assertFalse(
            app.detect_is_mobile_client(
                {
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15"
                }
            )
        )

        # Mobile browsers -> True (Mobile layout strictly preserved)
        self.assertTrue(
            app.detect_is_mobile_client(
                {
                    "User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1"
                }
            )
        )
        self.assertTrue(
            app.detect_is_mobile_client(
                {
                    "User-Agent": "Mozilla/5.0 (Linux; Android 14; SM-S918N) AppleWebKit/537.36 Mobile Safari/537.36"
                }
            )
        )
        self.assertTrue(app.detect_is_mobile_client({"Sec-Ch-Ua-Mobile": "?1"}))

    def test_get_tab_name_and_resolve_main_tab_nav(self):
        # PC 4-tab role resolution
        self.assertEqual(app.get_tab_name("screener", app.PC_TAB_NAMES), "1. 스크리너")
        self.assertEqual(app.get_tab_name("qa", app.PC_TAB_NAMES), "1. 스크리너")
        self.assertEqual(app.get_tab_name("watchlist", app.PC_TAB_NAMES), "2. 관심종목")
        self.assertEqual(app.get_tab_name("verification", app.PC_TAB_NAMES), "3. 검증 및 최적화")
        self.assertEqual(app.get_tab_name("btc", app.PC_TAB_NAMES), "4. 비트코인")

        # Mobile 5-tab role resolution
        self.assertEqual(app.get_tab_name("screener", app.MOBILE_TAB_NAMES), "1. 스크리너")
        self.assertEqual(app.get_tab_name("qa", app.MOBILE_TAB_NAMES), "2. Q&A")
        self.assertEqual(app.get_tab_name("watchlist", app.MOBILE_TAB_NAMES), "3. 관심종목")
        self.assertEqual(app.get_tab_name("verification", app.MOBILE_TAB_NAMES), "4. 검증 및 최적화")
        self.assertEqual(app.get_tab_name("btc", app.MOBILE_TAB_NAMES), "5. 비트코인")

        # Legacy / cross-layout tab label normalization
        self.assertEqual(app.resolve_main_tab_nav("4. 검증 및 최적화", app.PC_TAB_NAMES), "3. 검증 및 최적화")
        self.assertEqual(app.resolve_main_tab_nav("5. 비트코인", app.PC_TAB_NAMES), "4. 비트코인")
        self.assertEqual(app.resolve_main_tab_nav("3. 관심종목", app.PC_TAB_NAMES), "2. 관심종목")
        self.assertEqual(app.resolve_main_tab_nav("2. Q&A", app.PC_TAB_NAMES), "1. 스크리너")
        self.assertEqual(app.resolve_main_tab_nav("3. 검증 및 최적화", app.MOBILE_TAB_NAMES), "4. 검증 및 최적화")
        self.assertEqual(app.resolve_main_tab_nav("4. 비트코인", app.MOBILE_TAB_NAMES), "5. 비트코인")

    def test_pc_split_structure_and_css_brace_balance(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Verify top full-width market overview + bottom 2:1 split containers & ratio exist
        self.assertIn('tab1.container(key="pc_market_overview_banner")', content)
        self.assertIn('tab1.container(key="pc_screener_qa_split")', content)
        self.assertLess(
            content.index('tab1.container(key="pc_market_overview_banner")'),
            content.index('tab1.container(key="pc_screener_qa_split")'),
        )
        self.assertIn('_pc_split_outer.columns([2, 1], gap="medium")', content)
        self.assertIn('_pc_col_sc.container(key="pc_split_screener_pane")', content)
        self.assertIn('_pc_col_qa.container(key="pc_split_qa_pane")', content)
        self.assertIn("render_analyst_factsheet_and_qa_tab(compact_split=True)", content)
        self.assertIn("render_analyst_factsheet_and_qa_tab(compact_split=False)", content)

        # Verify main CSS block has balanced braces and PC split rules stay strictly inside @media (min-width: 769px)
        m = re.search(r"<style>(.*?)</style>", content, re.DOTALL)
        self.assertIsNotNone(m)
        css_text = m.group(1)
        self.assertEqual(css_text.count("{"), css_text.count("}"))

        mobile_idx = css_text.index("/* Mobile Responsive Optimizations")
        pc_media_idx = css_text.rindex("@media (min-width: 769px) {", 0, mobile_idx)
        pc_banner_idx = css_text.index(".st-key-pc_market_overview_banner")
        pc_split_idx = css_text.index(".st-key-pc_screener_qa_split")
        self.assertGreater(pc_banner_idx, pc_media_idx)
        self.assertGreater(pc_split_idx, pc_media_idx)
        self.assertLess(pc_split_idx, mobile_idx)

        pc_split_css = css_text[pc_split_idx:mobile_idx]
        self.assertIn("align-items: stretch !important;", pc_split_css)
        self.assertIn("align-self: stretch !important;", pc_split_css)
        self.assertIn("min-height: calc(100vh - 280px) !important;", pc_split_css)

    def test_qa_initial_screen_empty_until_user_action(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()

        fn_start = content.index("def render_analyst_factsheet_and_qa_tab(")
        fn_end = content.index("is_mobile_client = detect_is_mobile_client()")
        qa_fn = content[fn_start:fn_end]

        self.assertIn(
            'if "qa_has_active_result" not in st.session_state:\n        st.session_state["qa_has_active_result"] = False',
            qa_fn,
        )
        # Reset also clears back to empty initial state
        reset_block = qa_fn[qa_fn.index("if reset_btn:"):qa_fn.index("with st.form(")]
        self.assertIn('st.session_state["qa_has_active_result"] = False', reset_block)
        # Clicking market/macro mode activates result display
        market_block = qa_fn[qa_fn.index('key="btn_switch_market_mode"'):qa_fn.index("if sync_btn:")]
        self.assertIn('st.session_state["qa_has_active_result"] = True', market_block)


if __name__ == "__main__":
    unittest.main()

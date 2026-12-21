import os
import unittest
import pandas as pd

from src.ui.screener_table import (
    SCREENER_COLUMN_SPECS,
    _SCREENER_TABLE_CSS,
    _SCREENER_TABLE_JS,
    build_screener_table_payload,
    resolve_selection_indices,
)


class TestScreenerCenteredTable(unittest.TestCase):
    def test_css_centers_all_headers_and_center_cells(self):
        th_idx = _SCREENER_TABLE_CSS.index(".sc-tbl thead th {")
        th_block = _SCREENER_TABLE_CSS[th_idx:_SCREENER_TABLE_CSS.index("}", th_idx)]
        self.assertIn("text-align: center;", th_block)

        td_idx = _SCREENER_TABLE_CSS.index(".sc-td-center {")
        td_block = _SCREENER_TABLE_CSS[td_idx:_SCREENER_TABLE_CSS.index("}", td_idx)]
        self.assertIn("text-align: center;", td_block)

    def test_column_specs_order_alignment_and_labels(self):
        spec_by_key = {s["key"]: s for s in SCREENER_COLUMN_SPECS}
        keys = [s["key"] for s in SCREENER_COLUMN_SPECS]

        self.assertEqual(spec_by_key["market"]["align"], "center")
        self.assertEqual(spec_by_key["code"]["align"], "center")
        self.assertLess(keys.index("close"), keys.index("expected_upside_pct"))
        self.assertEqual(
            [k for k in keys if k in ("change_pct", "high_pct", "low_pct", "open_pct")],
            ["change_pct", "high_pct", "low_pct", "open_pct"],
        )

        for spec in SCREENER_COLUMN_SPECS:
            self.assertNotIn("(%)", spec["label"])

    def test_payload_formatting_and_nan_safety(self):
        df = pd.DataFrame(
            [
                {
                    "market": "KOSDAQ",
                    "code": "092870",
                    "name": "엑시콘",
                    "close": 74000,
                    "expected_upside_pct": 5.5,
                    "change_pct": 18.59,
                    "open_pct": 0.96,
                    "high_pct": 18.59,
                    "low_pct": -3.37,
                    "score": 97.0,
                    "label": "초강세(급등주도)",
                    "reason_summary": "[초급등 주도주] 대금 426억",
                },
                {
                    "market": "KOSPI",
                    "code": "034730",
                    "name": "SK",
                    "close": float("nan"),
                    "expected_upside_pct": float("nan"),
                    "change_pct": float("nan"),
                    "open_pct": 0.0,
                    "high_pct": 1.25,
                    "low_pct": -0.5,
                    "score": float("nan"),
                    "label": "강세(당일단타)",
                    "reason_summary": None,
                },
            ]
        )

        payload = build_screener_table_payload(
            df,
            height=420,
            selected_rows=[0, 99, -1],
            clicked_row=5,
        )
        self.assertEqual(payload["height"], 420)
        self.assertEqual(payload["selected_rows"], [0])
        self.assertIsNone(payload["clicked_row"])
        self.assertEqual(len(payload["rows"]), 2)

        r0 = payload["rows"][0]
        self.assertEqual(r0["orig_idx"], 0)
        self.assertEqual(r0["disp"]["market"], "KOSDAQ")
        self.assertEqual(r0["disp"]["code"], "092870")
        self.assertEqual(r0["disp"]["close"], "74,000원")
        self.assertEqual(r0["disp"]["expected_upside_pct"], "+5.5%")
        self.assertEqual(r0["disp"]["change_pct"], "+18.59%")
        self.assertEqual(r0["disp"]["low_pct"], "-3.37%")
        self.assertEqual(r0["disp"]["score"], "97.0점")

        r1 = payload["rows"][1]
        self.assertEqual(r1["disp"]["close"], "0원")
        self.assertEqual(r1["disp"]["expected_upside_pct"], "+0.0%")
        self.assertEqual(r1["disp"]["score"], "0.0점")
        self.assertEqual(r1["disp"]["reason_summary"], "")

    def test_resolve_selection_indices_tracks_codes_across_reorder(self):
        df = pd.DataFrame(
            [
                {"code": "034730", "name": "SK"},
                {"code": "092870", "name": "엑시콘"},
                {"code": "089970", "name": "브이엠"},
            ]
        )
        # Previously row 0 was 092870, now 092870 moved to row 1
        rows, clicked = resolve_selection_indices(
            df,
            {"rows": [0], "clicked_row": 2, "codes": ["092870"], "clicked_code": "089970"},
        )
        self.assertEqual(rows, [1])
        self.assertEqual(clicked, 2)

        # Fallback when codes are not present
        rows_fb, clicked_fb = resolve_selection_indices(
            df,
            {"rows": [0, 5], "clicked_row": 1},
        )
        self.assertEqual(rows_fb, [0])
        self.assertEqual(clicked_fb, 1)

    def test_js_wires_name_click_and_checkbox_state(self):
        self.assertIn("sc-name-btn", _SCREENER_TABLE_JS)
        self.assertIn("setStateValue(\"selection\"", _SCREENER_TABLE_JS)
        self.assertIn("__scSortState", _SCREENER_TABLE_JS)

    def test_app_wires_centered_screener_table(self):
        app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()
        self.assertIn("from src.ui.screener_table import render_centered_screener_table", content)
        self.assertIn('key="screener_centered_grid_v2"', content)


if __name__ == "__main__":
    unittest.main()

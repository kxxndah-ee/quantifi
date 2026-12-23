"""
Unit tests for In-App Real Trade Execution Journal & Optimizer Feedback Integration.
"""

import os
import tempfile
import unittest
from unittest.mock import patch

from src.database.models import init_db, get_db_connection
from src.database.trade_journal import (
    record_user_trade,
    get_user_trade,
    update_user_trade,
    list_user_trades,
    delete_user_trade,
    analyze_user_trade_feedback,
    classify_time_slot,
    compute_hold_minutes,
)
from src.core.daily_verifier import evaluate_multi_horizon_tuning_impact


class TestTradeJournal(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self._tmp.close()
        self.db_path = self._tmp.name
        init_db(self.db_path)

    def tearDown(self):
        if os.path.exists(self.db_path):
            try:
                os.remove(self.db_path)
            except OSError:
                pass

    def test_time_slot_and_hold_minutes(self):
        self.assertEqual(classify_time_slot("09:10"), "09:00~09:30 장초반")
        self.assertEqual(classify_time_slot("09:45"), "09:30~10:30 골든타임")
        self.assertEqual(classify_time_slot("11:30"), "10:30~13:00 중반/점심")
        self.assertEqual(classify_time_slot("13:20"), "13:00~14:30 오후장")
        self.assertEqual(classify_time_slot("15:20"), "14:30~15:30 마감/종배")
        self.assertEqual(compute_hold_minutes("2026-12-22", "09:15", "2026-12-22", "10:05"), 50)

    def test_record_list_delete_trade(self):
        saved = record_user_trade(
            stock_query="삼성전자",
            entry_date="2026-12-22",
            entry_time="9:15",
            entry_price=70000,
            exit_date="2026-12-22",
            exit_time="10:00",
            exit_price=72800,
            shares=10,
            strategy_mode="실시간 당일 단타",
            exit_reason="익절",
            notes="2차 돌파",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertEqual(saved["code"], "005930")
        self.assertEqual(saved["name"], "삼성전자")
        self.assertEqual(saved["entry_time"], "09:15")
        self.assertEqual(saved["exit_time"], "10:00")
        self.assertEqual(saved["hold_minutes"], 45)
        self.assertAlmostEqual(saved["return_pct"], 4.0, places=2)

        # Open position (no exit price)
        open_tr = record_user_trade(
            stock_query="000660",
            entry_date="2026-12-22",
            entry_time="14:10",
            entry_price=180000,
            exit_price=0,
            exit_reason="보유중(미청산)",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertIsNone(open_tr["return_pct"])
        self.assertIsNone(open_tr["hold_minutes"])

        df = list_user_trades(db_path=self.db_path)
        self.assertEqual(len(df), 2)

        # Update existing trade (e.g. fix exit time/price and date slash format)
        updated = update_user_trade(
            trade_id=saved["id"],
            stock_query="삼성전자",
            entry_date="2026/12/22",
            entry_time="09:20",
            entry_price=70000,
            exit_date="2026/12/22",
            exit_time="10:35",
            exit_price=73500,
            shares=20,
            strategy_mode="스나이퍼 고확신",
            exit_reason=None,  # auto-classifies as 익절
            notes="수정 완료",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertIsNotNone(updated)
        self.assertEqual(updated["entry_date"], "2026-12-22")
        self.assertEqual(updated["hold_minutes"], 75)
        self.assertEqual(updated["shares"], 20)
        self.assertEqual(updated["strategy_mode"], "스나이퍼 고확신")
        self.assertEqual(updated["exit_reason"], "익절")
        self.assertGreater(updated["return_pct"], 4.0)

        fetched = get_user_trade(saved["id"], db_path=self.db_path)
        self.assertEqual(fetched["notes"], "수정 완료")

        self.assertTrue(delete_user_trade(saved["id"], db_path=self.db_path))
        df_after = list_user_trades(db_path=self.db_path)
        self.assertEqual(len(df_after), 1)

    def test_feedback_activation_and_time_slot_diagnosis(self):
        # 3 losing trades in 09:00~09:30, 3 winning trades in 09:30~10:30 -> 6 settled trades
        samples = [
            ("005930", "09:05", 70000, "09:20", 67900, "손절"),
            ("000660", "09:10", 180000, "09:25", 174600, "손절"),
            ("035420", "09:15", 200000, "09:40", 193500, "손절"),
            ("005380", "09:45", 240000, "10:30", 249600, "익절"),
            ("068270", "09:50", 190000, "10:55", 196800, "익절"),
            ("005930", "10:05", 71000, "11:10", 72600, "분할익절"),
        ]
        for code, et, ep, xt, xp, reason in samples:
            record_user_trade(
                stock_query=code,
                entry_date="2026-12-22",
                entry_time=et,
                entry_price=ep,
                exit_date="2026-12-22",
                exit_time=xt,
                exit_price=xp,
                strategy_mode="실시간 당일 단타",
                exit_reason=reason,
                enrich_indicators=False,
                db_path=self.db_path,
            )

        fb = analyze_user_trade_feedback(db_path=self.db_path)
        self.assertTrue(fb["optimizer_active"])
        self.assertGreater(fb["optimizer_weight"], 0.0)
        self.assertEqual(fb["total_trades"], 6)
        self.assertEqual(fb["hits"], 3)
        self.assertEqual(fb["win_rate"], 50.0)
        self.assertEqual(fb["feedback_adjustments"].get("preferred_time_slot"), "09:30~10:30 골든타임")
        self.assertEqual(fb["feedback_adjustments"].get("avoid_time_slot"), "09:00~09:30 장초반")
        self.assertLess(fb["feedback_adjustments"].get("max_gap_delta", 0.0), 0.0)
        self.assertFalse(fb["time_slot_summary"].empty)
        self.assertFalse(fb["strategy_summary"].empty)
        self.assertFalse(fb["hold_summary"].empty)

        # Verify optimizer incorporates active user feedback proposals cleanly
        with patch("src.database.trade_journal.analyze_user_trade_feedback", return_value=fb):
            meta = evaluate_multi_horizon_tuning_impact()
        self.assertIn("user_trade_feedback", meta)
        self.assertEqual(meta["best_proposals"].get("sc_opt_preferred_time_slot"), "09:30~10:30 골든타임")
        self.assertEqual(meta["best_proposals"].get("sc_opt_avoid_time_slot"), "09:00~09:30 장초반")
        self.assertIn("사용자 실매매 6건", meta["best_rationale"])

    def test_json_mirror_sync_and_hydration(self):
        from src.database.trade_journal import _sync_trades_to_json, _hydrate_trades_from_json_if_empty
        record_user_trade(
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=70000,
            exit_date="2026-12-22",
            exit_time="10:10",
            exit_price=72100,
            shares=10,
            strategy_mode="실시간 당일 단타",
            exit_reason="익절",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        tmp_json = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
        tmp_json.close()
        tmp_db2 = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp_db2.close()
        try:
            _sync_trades_to_json(db_path=self.db_path, json_path=tmp_json.name)
            init_db(tmp_db2.name)
            restored = _hydrate_trades_from_json_if_empty(db_path=tmp_db2.name, json_path=tmp_json.name)
            self.assertEqual(restored, 1)
            df_restored = list_user_trades(db_path=tmp_db2.name)
            self.assertEqual(len(df_restored), 1)
            self.assertEqual(df_restored.iloc[0]["code"], "005930")
        finally:
            for p in (tmp_json.name, tmp_db2.name):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    def test_inline_table_edit_and_batch_delete(self):
        import pandas as pd
        from src.database.trade_journal import apply_inline_trade_edits, delete_user_trades_batch

        r1 = record_user_trade(
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=70000,
            exit_date="2026-12-22",
            exit_time="10:10",
            exit_price=71400,
            shares=10,
            strategy_mode="실시간 당일 단타",
            exit_reason="익절",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        r2 = record_user_trade(
            stock_query="000660",
            entry_date="2026-12-21",
            entry_time="09:15",
            entry_price=180000,
            exit_date="2026-12-22",
            exit_time="09:30",
            exit_price=175000,
            shares=5,
            strategy_mode="실시간 당일 단타",
            exit_reason="손절",
            enrich_indicators=False,
            db_path=self.db_path,
        )

        orig_df = pd.DataFrame([
            {
                "선택": False, "No": 1,
                "일시": "매수 2026-12-22 09:15\n매도 2026-12-22 10:10",
                "종목명": "삼성전자", "코드": "005930", "전략": "실시간 당일 단타",
                "매수가": 70000, "수량": 10, "매도가": 71400, "구분": "익절", "메모": "",
            },
            {
                "선택": False, "No": 2,
                "일시": "매수 2026-12-21 09:15\n매도 2026-12-22 09:30",
                "종목명": "SK하이닉스", "코드": "000660", "전략": "실시간 당일 단타",
                "매수가": 180000, "수량": 5, "매도가": 175000, "구분": "손절", "메모": "",
            },
        ])
        edited_df = orig_df.copy()
        edited_df.loc[0, "일시"] = "매수 2026-12-22 09:20\n매도 2026-12-22 10:50"
        edited_df.loc[0, "매도가"] = 73500
        edited_df.loc[0, "메모"] = "인라인 수정 테스트"

        updated = apply_inline_trade_edits(
            orig_df, edited_df, [r1["id"], r2["id"]], enrich_indicators=False, db_path=self.db_path
        )
        self.assertEqual(len(updated), 1)
        self.assertEqual(updated[0]["entry_time"], "09:20")
        self.assertEqual(updated[0]["exit_time"], "10:50")
        self.assertEqual(updated[0]["hold_minutes"], 90)
        self.assertEqual(updated[0]["notes"], "인라인 수정 테스트")
        self.assertGreater(updated[0]["return_pct"], 4.0)

        # Batch delete checked rows
        del_cnt = delete_user_trades_batch([r1["id"], r2["id"]], db_path=self.db_path)
        self.assertEqual(del_cnt, 2)
        self.assertTrue(list_user_trades(db_path=self.db_path).empty)

    def test_v2_editable_trade_table_payload_and_apply(self):
        from src.ui.trade_journal_table import (
            build_trade_journal_table_payload,
            apply_v2_trade_edits,
            _TJ_TABLE_CSS,
            _TJ_TABLE_JS,
        )

        rec = record_user_trade(
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=70000,
            exit_date="2026-12-22",
            exit_time="10:10",
            exit_price=71400,
            shares=10,
            strategy_mode="실시간 당일 단타",
            exit_reason="익절",
            enrich_indicators=False,
            db_path=self.db_path,
        )
        df = list_user_trades(db_path=self.db_path)
        payload = build_trade_journal_table_payload(df)
        self.assertEqual(len(payload["rows"]), 1)
        row = payload["rows"][0]
        self.assertEqual(row["no"], 1)
        self.assertEqual(row["buy_dt"], "2026-12-22 09:15")
        self.assertEqual(row["sell_dt"], "2026-12-22 10:10")
        self.assertEqual(row["hold_disp"], "55분")

        # Verify centered headers, 2-line datetime layout, right-aligned return/hold, centered exit_reason
        self.assertIn("text-align: center !important;", _TJ_TABLE_CSS)
        self.assertIn("flex-direction: column;", _TJ_TABLE_CSS)
        self.assertIn('{ key: "return_disp", label: "수익률(%)", cls: "tj-td-right"', _TJ_TABLE_JS)
        self.assertIn('{ key: "hold_disp", label: "보유(분)", cls: "tj-td-right"', _TJ_TABLE_JS)
        self.assertIn('{ key: "exit_reason", label: "구분", cls: "tj-td-center"', _TJ_TABLE_JS)

        updated = apply_v2_trade_edits(
            [{
                "id": rec["id"],
                "buy_dt": "2026-12-22 09:20",
                "sell_dt": "2026-12-22 10:50",
                "name": "삼성전자",
                "code": "005930",
                "orig_name": "삼성전자",
                "orig_code": "005930",
                "strategy_mode": "스나이퍼 고확신",
                "shares": 25,
                "entry_price": 70000,
                "exit_price": 73500,
                "exit_reason": "분할익절",
                "notes": "v2 수정 확인",
            }],
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertEqual(len(updated), 1)
        self.assertEqual(updated[0]["hold_minutes"], 90)
        self.assertEqual(updated[0]["shares"], 25)
        self.assertEqual(updated[0]["exit_reason"], "분할익절")
        self.assertEqual(updated[0]["notes"], "v2 수정 확인")

    def test_trading_cost_commission_and_tax_calculation(self):
        # 1) Commission + tax entered, trading_cost blank -> auto-sums trading_cost = 1500
        tr = record_user_trade(
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=10000,
            exit_date="2026-12-22",
            exit_time="10:00",
            exit_price=10500,
            shares=100,  # invested = 1,000,000, gross = +50,000 (+5.00%)
            commission=500,
            tax=1000,
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertEqual(tr["trading_cost"], 1500.0)
        self.assertEqual(tr["commission"], 500.0)
        self.assertEqual(tr["tax"], 1000.0)
        self.assertEqual(tr["pnl_amount"], 48500.0)
        self.assertAlmostEqual(tr["return_pct"], 4.85, places=2)

        # 2) Explicit trading_cost entered alongside commission/tax -> no double counting
        upd = update_user_trade(
            trade_id=tr["id"],
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=10000,
            exit_date="2026-12-22",
            exit_time="10:00",
            exit_price=10500,
            shares=100,
            trading_cost=2000,
            commission=500,
            tax=1500,
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertEqual(upd["trading_cost"], 2000.0)
        self.assertEqual(upd["pnl_amount"], 48000.0)
        self.assertAlmostEqual(upd["return_pct"], 4.80, places=2)

        # 3) Inline edit changing tax only while trading_cost equals old sum -> auto-resyncs trading_cost
        upd2 = update_user_trade(
            trade_id=tr["id"],
            stock_query="005930",
            entry_date="2026-12-22",
            entry_time="09:15",
            entry_price=10000,
            exit_date="2026-12-22",
            exit_time="10:00",
            exit_price=10500,
            shares=100,
            trading_cost=2000,
            commission=500,
            tax=2500,
            enrich_indicators=False,
            db_path=self.db_path,
        )
        self.assertEqual(upd2["trading_cost"], 3000.0)
        self.assertEqual(upd2["pnl_amount"], 47000.0)
        self.assertAlmostEqual(upd2["return_pct"], 4.70, places=2)


    def test_replace_all_user_trades_and_versioned_envelope(self):
        from src.database.trade_journal import (
            replace_all_user_trades,
            _parse_trades_json_blob,
            _write_local_trades_json,
            _hydrate_trades_from_json_if_empty,
        )

        # Seed initial stale row
        record_user_trade(
            stock_query="005930",
            entry_date="2026-12-21",
            entry_time="09:15",
            entry_price=70000,
            exit_date="2026-12-21",
            exit_time="10:00",
            exit_price=71000,
            shares=10,
            enrich_indicators=False,
            db_path=self.db_path,
        )

        # Simulate browser auto-backup restoring 2 newer trades
        restored_rows = [
            {
                "entry_date": "2026-12-22",
                "entry_time": "09:35",
                "code": "419050",
                "name": "삼기에너지솔루션즈",
                "entry_price": 1835.0,
                "shares": 100,
                "exit_date": "2026-12-22",
                "exit_time": "10:15",
                "exit_price": 1950.0,
                "pnl_amount": 11500.0,
                "return_pct": 6.27,
                "exit_reason": "익절",
                "strategy_mode": "실시간 당일 단타",
                "hold_minutes": 40,
                "trading_cost": 0.0,
                "commission": 0.0,
                "tax": 0.0,
                "notes": "복원 테스트",
                "created_at": "2026-12-22 10:20:00",
            },
            {
                "entry_date": "2026-12-23",
                "entry_time": "09:40",
                "code": "046970",
                "name": "우리로",
                "entry_price": 8000.0,
                "shares": 50,
                "exit_date": "2026-12-23",
                "exit_time": "10:05",
                "exit_price": 8400.0,
                "pnl_amount": 20000.0,
                "return_pct": 5.0,
                "exit_reason": "익절",
                "strategy_mode": "실시간 당일 단타",
                "hold_minutes": 25,
                "trading_cost": 0.0,
                "commission": 0.0,
                "tax": 0.0,
                "notes": "",
                "created_at": "2026-12-23 10:10:00",
            },
        ]
        cnt = replace_all_user_trades(restored_rows, updated_at_ms=1797990000000, db_path=self.db_path, sync_github=False)
        self.assertEqual(cnt, 2)
        df_after = list_user_trades(db_path=self.db_path)
        self.assertEqual(len(df_after), 2)
        self.assertSetEqual(set(df_after["code"].tolist()), {"419050", "046970"})

        # Verify v2 envelope parsing & hydration overriding stale rows
        json_path = os.path.join(os.path.dirname(self.db_path), "v2_trades.json")
        env = _write_local_trades_json(restored_rows[:1], 1797990009999, json_path=json_path)
        rev_ms, parsed_rows = _parse_trades_json_blob(env)
        self.assertEqual(rev_ms, 1797990009999)
        self.assertEqual(len(parsed_rows), 1)
        hydrated = _hydrate_trades_from_json_if_empty(db_path=self.db_path, json_path=json_path)
        self.assertEqual(hydrated, 1)
        df_hydrated = list_user_trades(db_path=self.db_path)
        self.assertEqual(len(df_hydrated), 1)
        self.assertEqual(df_hydrated.iloc[0]["code"], "419050")


if __name__ == "__main__":
    unittest.main()

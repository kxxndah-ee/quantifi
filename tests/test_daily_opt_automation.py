import os
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch

from src.database.models import KST_TZ
from src.automation.daily_opt_runner import (
    DAILY_OPT_SCHEDULE_HOUR,
    DAILY_OPT_SCHEDULE_MINUTE,
    is_daily_opt_due,
    load_daily_opt_state,
    normalize_tuning_proposals,
    run_daily_verification_and_optimization,
    save_daily_opt_state,
)


class TestDaily0859VerificationAutomation(unittest.TestCase):
    def test_schedule_constants_are_0859_kst(self):
        self.assertEqual(DAILY_OPT_SCHEDULE_HOUR, 8)
        self.assertEqual(DAILY_OPT_SCHEDULE_MINUTE, 59)

    def test_is_daily_opt_due_cutoff_logic(self):
        before_cutoff = datetime(2026, 12, 16, 8, 58, 59, tzinfo=KST_TZ)
        at_cutoff = datetime(2026, 12, 16, 8, 59, 0, tzinfo=KST_TZ)
        after_cutoff = datetime(2026, 12, 16, 9, 10, 0, tzinfo=KST_TZ)

        yesterday_state = {"last_run_at": "2026-12-15 08:59:12"}
        today_early_state = {"last_run_at": "2026-12-16 08:58:40"}
        today_done_state = {"last_run_at": "2026-12-16 08:59:05"}

        # Before 08:59 KST -> wait for schedule
        self.assertFalse(is_daily_opt_due(before_cutoff, None))
        self.assertFalse(is_daily_opt_due(before_cutoff, yesterday_state))

        # At/after 08:59 KST -> due if missing, yesterday, or ran before 08:59
        self.assertTrue(is_daily_opt_due(at_cutoff, None))
        self.assertTrue(is_daily_opt_due(at_cutoff, yesterday_state))
        self.assertTrue(is_daily_opt_due(after_cutoff, today_early_state))

        # At/after 08:59 KST -> NOT due if already ran at/after 08:59 today
        self.assertFalse(is_daily_opt_due(after_cutoff, today_done_state))

    def test_save_and_load_state_roundtrip_preserves_tuple_slider(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "daily_opt_state.json")
            self.assertIsNone(load_daily_opt_state(state_file))

            payload = {
                "trigger_source": "github_actions_0859",
                "last_run_at": "2026-12-16 08:59:15",
                "last_run_date": "2026-12-16",
                "best_horizon_label": "최근 주간 진단 (5거래일)",
                "best_expected_return": 3.85,
                "best_expected_win_rate": 76.4,
                "best_proposals": {
                    "sc_intraday_gain_range": (3.0, 8.0),
                    "sc_min_daytrade_val": 200,
                    "sc_min_score": 72.0,
                },
                "status": "completed",
            }
            save_daily_opt_state(payload, state_path=state_file)
            loaded = load_daily_opt_state(state_file)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["scheduled_time_kst"], "08:59")
            self.assertEqual(loaded["last_run_at"], "2026-12-16 08:59:15")
            self.assertIsInstance(loaded["best_proposals"]["sc_intraday_gain_range"], tuple)
            self.assertEqual(loaded["best_proposals"]["sc_intraday_gain_range"], (3.0, 8.0))
            self.assertEqual(loaded["best_proposals"]["sc_min_daytrade_val"], 200)

    def test_normalize_tuning_proposals_handles_list_and_none(self):
        self.assertEqual(normalize_tuning_proposals(None), {})
        norm = normalize_tuning_proposals({"sc_intraday_gain_range": [2.5, 9.5], "sc_min_score": 70.0})
        self.assertEqual(norm["sc_intraday_gain_range"], (2.5, 9.5))
        self.assertIsInstance(norm["sc_intraday_gain_range"], tuple)

    def test_runner_pipeline_persists_state(self):
        fake_meta = {
            "best_horizon_key": "weekly",
            "best_horizon_label": "최근 주간 진단 (5거래일)",
            "best_expected_return": 3.85,
            "best_expected_win_rate": 76.4,
            "best_proposals": {
                "sc_intraday_gain_range": (3.0, 8.0),
                "sc_min_daytrade_val": 200,
            },
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "daily_opt_state.json")
            with patch("src.automation.daily_opt_runner.init_db") as mock_init, \
                 patch("src.database.diary_manager.settle_pending_predictions", return_value=[{"id": 1}]) as mock_settle, \
                 patch("src.core.daily_verifier.run_weekly_batch_verification", return_value={"total_days": 5}) as mock_weekly, \
                 patch("src.core.daily_verifier.evaluate_multi_horizon_tuning_impact", return_value=fake_meta) as mock_meta:
                res = run_daily_verification_and_optimization(
                    trigger_source="test_0859",
                    limit_days=5,
                    force_refresh=False,
                    state_path=state_file,
                )
                mock_init.assert_called_once()
                mock_settle.assert_called_once()
                mock_weekly.assert_called_once_with(
                    limit_days=5,
                    force_refresh=False,
                    sample_pool_size=30,
                    max_runtime_sec=None,
                )
                mock_meta.assert_called_once()
                self.assertEqual(res["scheduled_time_kst"], "08:59")
                self.assertEqual(res["settled_count"], 1)
                self.assertEqual(res["status"], "completed")
                self.assertTrue(os.path.exists(state_file))

    def test_github_workflow_and_scheduler_and_app_wiring(self):
        root = os.path.dirname(os.path.dirname(__file__))

        wf_path = os.path.join(root, ".github", "workflows", "daily_verification_opt.yml")
        self.assertTrue(os.path.exists(wf_path))
        with open(wf_path, "r", encoding="utf-8") as f:
            wf_txt = f.read()
        self.assertIn("cron: '59 23 * * *'", wf_txt)
        self.assertIn("workflow_dispatch:", wf_txt)
        self.assertIn("python -m src.automation.daily_opt_runner", wf_txt)
        self.assertIn("data/daily_opt_state.json", wf_txt)

        sched_path = os.path.join(root, "src", "automation", "scheduler.py")
        with open(sched_path, "r", encoding="utf-8") as f:
            sched_txt = f.read()
        self.assertIn('day_of_week="*", hour=8, minute=59', sched_txt)
        self.assertIn('id="job_daily_verif_opt_0859"', sched_txt)

        app_path = os.path.join(root, "app.py")
        with open(app_path, "r", encoding="utf-8") as f:
            app_txt = f.read()
        self.assertIn("load_daily_opt_state", app_txt)
        self.assertIn("is_daily_opt_due", app_txt)
        self.assertIn("run_daily_verification_and_optimization", app_txt)
        self.assertIn("start_background_daily_opt_if_due", app_txt)
        self.assertNotIn('with st.spinner("매일 08:59 정기 검증 및 AI 최적화 자동 실행 중..."):', app_txt)
        self.assertIn('key="btn_tab4_manual_rerun"', app_txt)
        self.assertIn("_daily_opt_proposals", app_txt)

    def test_background_catchup_is_non_blocking_and_respects_cooldown(self):
        import threading
        import src.automation.daily_opt_runner as runner

        started = threading.Event()
        release = threading.Event()

        def _fake_run(**kwargs):
            started.set()
            release.wait(timeout=2.0)
            return {"status": "completed"}

        with tempfile.TemporaryDirectory() as tmpdir:
            state_file = os.path.join(tmpdir, "daily_opt_state.json")
            after_cutoff = datetime(2026, 12, 17, 9, 45, 0, tzinfo=KST_TZ)
            runner._BG_RUNNING = False
            runner._BG_LAST_ATTEMPT_MONO = 0.0
            try:
                with patch("src.automation.daily_opt_runner.run_daily_verification_and_optimization", side_effect=_fake_run):
                    ok1 = runner.start_background_daily_opt_if_due(
                        now_kst=after_cutoff,
                        state_path=state_file,
                        cooldown_sec=600.0,
                    )
                    self.assertTrue(ok1)
                    self.assertTrue(started.wait(timeout=1.0))
                    self.assertTrue(runner.is_background_daily_opt_running())
                    # Second call while running must be ignored
                    ok2 = runner.start_background_daily_opt_if_due(
                        now_kst=after_cutoff,
                        state_path=state_file,
                        cooldown_sec=600.0,
                    )
                    self.assertFalse(ok2)
                    release.set()
            finally:
                release.set()
                runner._BG_RUNNING = False
                runner._BG_LAST_ATTEMPT_MONO = 0.0


if __name__ == "__main__":
    unittest.main()

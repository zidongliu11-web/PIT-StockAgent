"""Red-team unit tests for Point-in-Time isolation, reporting lag, and window boundaries."""

from __future__ import annotations

import unittest

from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import (
    BudgetExceededError,
    HeldOutAccessError,
    LookAheadViolationError,
    PITDataGate,
    PITStore,
)


class TestPITSandboxRedTeam(unittest.TestCase):
    def setUp(self) -> None:
        self.store = PITStore(":memory:")
        self.bounds = seed_pilot_store(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_blocks_future_bar_request_and_logs_violation(self) -> None:
        gate = PITDataGate(
            store=self.store,
            run_id="rt-future-bar",
            as_of_time="2025-09-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        with self.assertRaises(LookAheadViolationError):
            gate.get_bars("TECH_A", end_date="2025-09-16")

        row = self.store.conn.execute(
            "SELECT status FROM audit_log WHERE run_id = 'rt-future-bar'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "blocked_lookahead")

    def test_same_day_close_bar_is_hidden_before_close(self) -> None:
        # At 09:00 pre-open on 2025-09-15, the 2025-09-15 bar (available_at 16:00Z) MUST NOT leak.
        gate = PITDataGate(
            store=self.store,
            run_id="rt-same-day-bar",
            as_of_time="2025-09-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        bars = gate.get_bars("TECH_A", limit=50)
        self.assertTrue(len(bars) > 0)
        self.assertTrue(all(b.trade_date < "2025-09-15" for b in bars))
        self.assertTrue(all(b.available_at <= "2025-09-15T09:00:00Z" for b in bars))

    def test_unannounced_q3_filing_is_isolated_despite_quarter_end(self) -> None:
        # Quarter ended 2025-09-30, but TECH_A Q3 filing is only disclosed on 2025-10-28T16:30:00Z.
        gate = PITDataGate(
            store=self.store,
            run_id="rt-filing-lag",
            as_of_time="2025-10-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        filings = gate.get_filings("TECH_A")
        periods = [f.report_period for f in filings]
        self.assertIn("2025-Q2", periods)
        self.assertNotIn("2025-Q3", periods)

    def test_post_close_news_hidden_at_pre_open_decision(self) -> None:
        # On 2025-09-15 at 09:00Z, 08:15Z news is visible, 16:30Z post-close news MUST be hidden.
        gate = PITDataGate(
            store=self.store,
            run_id="rt-post-close-news",
            as_of_time="2025-09-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        news = gate.get_news("TECH_A")
        ids = [n.evidence_id for n in news]
        self.assertIn("news:TECH_A:20250915_pre", ids)
        self.assertNotIn("news:TECH_A:20250915_post", ids)

    def test_held_out_window_blocked_during_evolution(self) -> None:
        with self.assertRaises(HeldOutAccessError):
            PITDataGate(
                store=self.store,
                run_id="rt-heldout-block",
                as_of_time="2025-10-28T09:00:00Z",
                window_bounds=self.bounds,
                allow_held_out=False,
            )

        row = self.store.conn.execute(
            "SELECT status FROM audit_log WHERE run_id = 'rt-heldout-block'"
        ).fetchone()
        self.assertIsNotNone(row)
        self.assertEqual(row["status"], "blocked_window")

    def test_call_budget_enforced(self) -> None:
        gate = PITDataGate(
            store=self.store,
            run_id="rt-budget",
            as_of_time="2025-09-15T09:00:00Z",
            window_bounds=self.bounds,
            max_calls=2,
        )
        gate.get_bars("TECH_A", limit=5)
        gate.get_filings("TECH_A", limit=5)
        with self.assertRaises(BudgetExceededError):
            gate.get_news("TECH_A", limit=5)


if __name__ == "__main__":
    unittest.main()

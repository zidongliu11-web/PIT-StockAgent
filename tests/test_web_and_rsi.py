"""Integration tests for real PIT DB leakage invariants and FastAPI workbench endpoints."""

from __future__ import annotations

import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from pit_stock_agent.pit_sandbox import PITStore
from pit_stock_agent.web_app import DEFAULT_DB, app


class TestRealDBAndWebWorkbench(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_DB.exists(), "Real PIT DB not present")
    def test_real_db_filings_strictly_obey_disclosure_lag(self) -> None:
        store = PITStore(DEFAULT_DB)
        try:
            rows = store.conn.execute(
                "SELECT evidence_id, report_period, available_at FROM filings"
            ).fetchall()
            self.assertGreaterEqual(len(rows), 200)
            q_end_map = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}
            for r in rows:
                year, q = r["report_period"].split("-")
                period_end = f"{year}-{q_end_map[q]}"
                avail_date = r["available_at"][:10]
                self.assertGreaterEqual(
                    avail_date,
                    period_end,
                    f"Filing {r['evidence_id']} has available_at {avail_date} < period_end {period_end}",
                )
        finally:
            store.close()

    @unittest.skipUnless(DEFAULT_DB.exists(), "Real PIT DB not present")
    def test_fastapi_overview_and_pit_snapshot_block_future_q3_filing(self) -> None:
        client = TestClient(app)
        ov = client.get("/api/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.json()
        self.assertEqual(ov_data["counts"]["tickers"], 20)
        self.assertGreater(ov_data["counts"]["bars"], 5000)

        # CATL (300750) 2026-Q3 ended 2026-09-30, disclosed 2026-10-21.
        # On 2026-10-15 pre-open, 2026-Q3 MUST be in blocked_future and NOT in visible!
        snap = client.get("/api/pit-snapshot", params={"ticker": "300750", "as_of_date": "2026-10-15"})
        self.assertEqual(snap.status_code, 200)
        s = snap.json()
        vis_periods = {f["report_period"] for f in s["visible"]["filings"]}
        blk_periods = {f["report_period"] for f in s["blocked_future"]["filings"]}
        self.assertNotIn("2026-Q3", vis_periods)
        self.assertIn("2026-Q3", blk_periods)

        # On 2026-10-22 pre-open (after 2026-10-21 disclosure), 2026-Q3 MUST unlock into visible!
        snap_after = client.get("/api/pit-snapshot", params={"ticker": "300750", "as_of_date": "2026-10-22"})
        self.assertEqual(snap_after.status_code, 200)
        vis_after = {f["report_period"] for f in snap_after.json()["visible"]["filings"]}
        self.assertIn("2026-Q3", vis_after)


if __name__ == "__main__":
    unittest.main()

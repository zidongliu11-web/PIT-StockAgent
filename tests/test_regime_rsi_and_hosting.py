"""Unit tests for regime-aware RSI attribution, held-out isolation, and ModelScope hosting kit."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from pit_stock_agent.data_ingestion import REAL_WINDOWS
from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import HeldOutAccessError, PITDataGate, PITStore
from pit_stock_agent.rsi_engine import (
    EpisodicMemory,
    RSISkillConfig,
    ResearchAgent,
    attribute_regime_errors,
    classify_market_volatility_regime,
    compute_pit_market_regime,
    evaluate_arm_on_window,
    run_controlled_rsi_rounds,
)
from pit_stock_agent.schemas import AgentDecision, BarRecord
from pit_stock_agent.web_app import DEFAULT_DB

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_bars(ticker: str, sector: str, closes: list[float]) -> list[BarRecord]:
    bars: list[BarRecord] = []
    for i, c in enumerate(closes):
        d = f"2025-09-{i + 1:02d}"
        bars.append(
            BarRecord(
                evidence_id=f"bar:{ticker}:{d}",
                ticker=ticker,
                sector=sector,
                trade_date=d,
                open=c,
                high=c * 1.005,
                low=c * 0.995,
                close=c,
                volume=1000.0,
                available_at=f"{d}T07:30:00Z",
            )
        )
    return bars


class TestRegimeAttributionAndHosting(unittest.TestCase):
    def setUp(self) -> None:
        self.store = PITStore(":memory:")
        self.bounds = seed_pilot_store(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_classifier_distinguishes_low_vol_trend_from_high_vol_chop(self) -> None:
        # Smooth steady uptrend (~0.4% daily moves, low vol, high trend efficiency)
        calm_closes = [100.0 * (1.004**i) for i in range(12)]
        calm_snap = classify_market_volatility_regime(
            {
                "A": _make_bars("A", "科技", calm_closes),
                "B": _make_bars("B", "医药", calm_closes),
            },
            as_of_date="2025-09-15",
            as_of_time="2025-09-15T01:00:00Z",
            vol_threshold=0.020,
        )
        self.assertEqual(calm_snap.regime, "low_vol_trend")
        self.assertLess(calm_snap.cross_sector_vol, 0.020)
        self.assertGreater(calm_snap.trend_efficiency, 0.8)

        # Violent alternating +/-5% whipsaws (high vol, very low trend efficiency)
        chop_closes = [100.0]
        for i in range(11):
            chop_closes.append(chop_closes[-1] * (1.05 if i % 2 == 0 else 0.95))
        chop_snap = classify_market_volatility_regime(
            {
                "A": _make_bars("A", "科技", chop_closes),
                "B": _make_bars("B", "医药", chop_closes),
            },
            as_of_date="2025-09-15",
            as_of_time="2025-09-15T01:00:00Z",
            vol_threshold=0.020,
        )
        self.assertEqual(chop_snap.regime, "high_vol_chop")
        self.assertGreater(chop_snap.cross_sector_vol, 0.03)
        self.assertLess(chop_snap.trend_efficiency, 0.3)

    def test_compute_pit_market_regime_logs_audit_traces(self) -> None:
        gate = PITDataGate(
            store=self.store,
            run_id="regime-pit-audit",
            as_of_time="2025-10-15T09:00:00Z",
            window_bounds=self.bounds,
            allow_held_out=False,
            max_calls=20,
        )
        snap = compute_pit_market_regime(gate, self.store.list_tickers(), vol_threshold=0.020)
        self.assertIn(snap.regime, ("low_vol_trend", "high_vol_chop"))
        self.assertEqual(gate.calls_used, len(self.store.list_tickers()))

    def test_regime_attribution_strictly_blocks_held_out_window(self) -> None:
        dummy_decision = AgentDecision(
            ticker="TECH_A",
            decision_date="2025-10-28",  # Strictly inside pilot held_out!
            as_of_time="2025-10-28T01:00:00Z",
            direction="up",
            confidence=0.6,
            target_weight=0.1,
            cited_evidence_ids=[],
            cited_metrics=[],
            reasoning_chain="Attempting regime attribution on held_out date.",
            model_version="test",
        )
        with self.assertRaises(HeldOutAccessError):
            attribute_regime_errors(
                store=self.store,
                bounds=self.bounds,
                decisions=[dummy_decision],
                window_mode="held_out",
            )
        # Even if caller lies and passes window_mode="evolution", held_out date MUST still be blocked!
        with self.assertRaises(HeldOutAccessError):
            attribute_regime_errors(
                store=self.store,
                bounds=self.bounds,
                decisions=[dummy_decision],
                window_mode="evolution",
            )

    def test_regime_attribution_runs_cleanly_on_evolution_and_validation(self) -> None:
        agent = ResearchAgent(RSISkillConfig(), EpisodicMemory(), model_tag="pilot-base")
        _, evo_decs, _ = evaluate_arm_on_window(
            self.store,
            self.bounds,
            agent,
            "evolution",
            run_id="pilot-evo-reg",
            rebalance_step=2,
            horizon_bars=1,
        )
        evo_rep = attribute_regime_errors(
            self.store, self.bounds, evo_decs, window_mode="evolution", horizon_bars=1
        )
        self.assertEqual(evo_rep.window_mode, "evolution")
        self.assertGreater(evo_rep.calibrated_vol_threshold, 0.0)
        self.assertIn("low_vol_trend", evo_rep.regime_breakdown)
        self.assertIn("high_vol_chop", evo_rep.regime_breakdown)

        _, val_decs, _ = evaluate_arm_on_window(
            self.store,
            self.bounds,
            agent,
            "validation",
            run_id="pilot-val-reg",
            rebalance_step=2,
            horizon_bars=1,
        )
        val_rep = attribute_regime_errors(
            self.store,
            self.bounds,
            val_decs,
            window_mode="validation",
            horizon_bars=1,
            vol_threshold=evo_rep.calibrated_vol_threshold,
        )
        self.assertEqual(val_rep.window_mode, "validation")

    @unittest.skipUnless(DEFAULT_DB.exists(), "Real PIT DB not present")
    def test_regime_aware_rsi_honestly_improves_risk_adjusted_metrics_with_zero_leakage(self) -> None:
        store = PITStore(DEFAULT_DB)
        try:
            base_skill = RSISkillConfig()
            base_mem = EpisodicMemory()

            val_base, _, _ = evaluate_arm_on_window(
                store, REAL_WINDOWS, ResearchAgent(base_skill, base_mem, "base-v"), "validation", "t-val-base"
            )
            held_base, _, _ = evaluate_arm_on_window(
                store,
                REAL_WINDOWS,
                ResearchAgent(base_skill, base_mem, "base-h"),
                "held_out",
                "t-held-base",
                allow_held_out=True,
            )

            skill, mem, rounds, _, evo_reg = run_controlled_rsi_rounds(
                store, REAL_WINDOWS, "full_rsi_3rounds", base_skill, base_mem
            )
            self.assertEqual(evo_reg.window_mode, "evolution")
            self.assertEqual(len(rounds), 3)

            val_rsi, _, _ = evaluate_arm_on_window(
                store, REAL_WINDOWS, ResearchAgent(skill, mem, "rsi-v", rsi_round=3), "validation", "t-val-rsi"
            )
            held_rsi, _, _ = evaluate_arm_on_window(
                store,
                REAL_WINDOWS,
                ResearchAgent(skill, mem, "rsi-h", rsi_round=3),
                "held_out",
                "t-held-rsi",
                allow_held_out=True,
            )

            # Strict zero-leakage & process invariants
            self.assertEqual(val_rsi.leakage_violations, 0)
            self.assertEqual(held_rsi.leakage_violations, 0)
            self.assertEqual(val_rsi.avg_process_score, 1.0)
            self.assertEqual(held_rsi.avg_process_score, 1.0)

            # Honest verification of risk-adjusted improvements on validation & held_out
            self.assertGreater(val_rsi.annualized_sharpe, val_base.annualized_sharpe)
            self.assertGreater(held_rsi.annualized_sharpe, held_base.annualized_sharpe)
            self.assertLess(held_rsi.max_drawdown, held_base.max_drawdown)
        finally:
            store.close()

    def test_root_app_and_requirements_hosting_kit(self) -> None:
        req_path = REPO_ROOT / "requirements.txt"
        self.assertTrue(req_path.exists())
        req_text = req_path.read_text(encoding="utf-8")
        for pkg in ("fastapi==", "uvicorn==", "pydantic==", "httpx=="):
            self.assertIn(pkg, req_text)

        app_path = REPO_ROOT / "app.py"
        self.assertTrue(app_path.exists())
        spec = importlib.util.spec_from_file_location("root_app_module", app_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["root_app_module"] = mod
        spec.loader.exec_module(mod)

        client = TestClient(mod.app)
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["status"], "ok")

        root_html = client.get("/")
        self.assertEqual(root_html.status_code, 200)
        self.assertIn("PIT-StockAgent", root_html.text)


if __name__ == "__main__":
    unittest.main()

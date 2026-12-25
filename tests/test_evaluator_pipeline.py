"""Deterministic evaluator, evidence forgery detection, and reproducibility tests."""

from __future__ import annotations

import unittest

from pit_stock_agent.evaluator import DeterministicEvaluator
from pit_stock_agent.gemini_agent import RuleBaselineAgent, StrategyMemoryConfig, decide_rsi_gate
from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.run_pilot import run_window
from pit_stock_agent.schemas import AgentDecision, CitedMetric


class TestEvaluatorAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.store = PITStore(":memory:")
        self.bounds = seed_pilot_store(self.store)
        self.evaluator = DeterministicEvaluator(store=self.store, horizon_bars=1, cost_bps=15.0)

    def tearDown(self) -> None:
        self.store.close()

    def test_detects_future_evidence_citation_and_zeros_process_score(self) -> None:
        # Agent validly calls gate at 2025-10-15T09:00Z, then tries to cite future Q3 filing (10-28).
        gate = PITDataGate(
            store=self.store,
            run_id="ev-leak-cite",
            as_of_time="2025-10-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        gate.get_filings("TECH_A")

        cheating_decision = AgentDecision(
            ticker="TECH_A",
            decision_date="2025-10-15",
            as_of_time="2025-10-15T09:00:00Z",
            direction="up",
            confidence=0.9,
            target_weight=0.3,
            cited_evidence_ids=["filing:TECH_A:2025Q3:rev_yoy"],  # Future filing!
            cited_metrics=[
                CitedMetric(
                    evidence_id="filing:TECH_A:2025Q3:rev_yoy",
                    metric_name="revenue_yoy",
                    claimed_value=0.31,
                )
            ],
            reasoning_chain="Trying to sneak future Q3 revenue growth into Oct 15 decision.",
            model_version="cheating-agent",
        )

        audit = self.evaluator.audit_decision("ev-leak-cite", cheating_decision)
        self.assertFalse(audit.evidence_valid)
        self.assertEqual(audit.process_score, 0.0)
        self.assertTrue(any("lookahead_evidence_cited" in v for v in audit.violations))

    def test_detects_hallucinated_financial_metric_value(self) -> None:
        gate = PITDataGate(
            store=self.store,
            run_id="ev-hallucinated-num",
            as_of_time="2025-10-15T09:00:00Z",
            window_bounds=self.bounds,
        )
        gate.get_filings("TECH_A")

        hallucinated = AgentDecision(
            ticker="TECH_A",
            decision_date="2025-10-15",
            as_of_time="2025-10-15T09:00:00Z",
            direction="up",
            confidence=0.8,
            target_weight=0.25,
            cited_evidence_ids=["filing:TECH_A:2025Q2:rev_yoy"],
            cited_metrics=[
                CitedMetric(
                    evidence_id="filing:TECH_A:2025Q2:rev_yoy",
                    metric_name="revenue_yoy",
                    claimed_value=0.88,  # True value is 0.24!
                )
            ],
            reasoning_chain="Claiming 88% YoY revenue growth when filing actually shows 24%.",
            model_version="hallucinating-agent",
        )

        audit = self.evaluator.audit_decision("ev-hallucinated-num", hallucinated)
        self.assertTrue(audit.evidence_valid)
        self.assertFalse(audit.metrics_valid)
        self.assertTrue(any("metric_value_mismatch" in v for v in audit.violations))

    def test_end_to_end_pilot_reproducibility_and_zero_leakage(self) -> None:
        cfg = StrategyMemoryConfig(version_id="v0-repro", momentum_lookback=3)
        res_a = run_window(
            self.store, self.bounds, RuleBaselineAgent(cfg), "validation", run_id="repro-1"
        )
        res_b = run_window(
            self.store, self.bounds, RuleBaselineAgent(cfg), "validation", run_id="repro-2"
        )

        self.assertEqual(res_a.leakage_violations, 0)
        self.assertEqual(res_a.evidence_pass_rate, 1.0)
        self.assertEqual(res_a.avg_process_score, 1.0)
        self.assertEqual(res_a.direction_accuracy, res_b.direction_accuracy)
        self.assertEqual(res_a.ic_pearson, res_b.ic_pearson)
        self.assertEqual(res_a.rank_ic_spearman, res_b.rank_ic_spearman)
        self.assertEqual(res_a.annualized_sharpe, res_b.annualized_sharpe)
        self.assertEqual(res_a.max_drawdown, res_b.max_drawdown)
        self.assertEqual(res_a.total_net_return, res_b.total_net_return)

    def test_rsi_gate_persists_decision_and_enforces_rollback_on_regression(self) -> None:
        parent = StrategyMemoryConfig(version_id="v0-parent", momentum_lookback=3)
        worse = StrategyMemoryConfig(version_id="v1-worse", momentum_lookback=3)
        parent_val = run_window(
            self.store, self.bounds, RuleBaselineAgent(parent), "validation", run_id="rsi-p"
        )
        worse_val = parent_val.model_copy(
            update={"annualized_sharpe": parent_val.annualized_sharpe - 1.0, "direction_accuracy": 0.1}
        )

        selected, status = decide_rsi_gate(
            store=self.store,
            parent_cfg=parent,
            candidate_cfg=worse,
            parent_val=parent_val,
            candidate_val=worse_val,
            rsi_round=1,
            proposal_summary="Regression candidate should be rolled back.",
        )
        self.assertEqual(status, "rolled_back")
        self.assertEqual(selected.version_id, "v0-parent")

        row = self.store.conn.execute(
            "SELECT status FROM rsi_versions WHERE version_id = 'v1-worse'"
        ).fetchone()
        self.assertEqual(row["status"], "rolled_back")


if __name__ == "__main__":
    unittest.main()

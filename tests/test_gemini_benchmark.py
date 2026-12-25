"""Unit tests for pure-Google Gemini multi-config benchmark runner and cost/token accounting."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pit_stock_agent.gemini_agent import (
    GeminiStockAgent,
    build_dry_run_gemini_response,
    estimate_gemini_cost_usd,
)
from pit_stock_agent.gemini_benchmark import (
    DEFAULT_GEMINI_CONFIG_ORDER,
    run_gemini_multi_config_benchmark,
)
from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import HeldOutAccessError, PITDataGate, PITStore


class TestGeminiMultiConfigBenchmark(unittest.TestCase):
    def setUp(self) -> None:
        self.store = PITStore(":memory:")
        self.bounds = seed_pilot_store(self.store)

    def tearDown(self) -> None:
        self.store.close()

    def test_requires_api_key_when_not_dry_run(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                GeminiStockAgent(model="gemini-2.5-flash", api_key=None, dry_run=False)

    def test_pure_google_endpoint_and_single_reflection_calls_twice(self) -> None:
        captured_urls: list[str] = []

        def spy_transport(url: str, body: dict) -> dict:
            captured_urls.append(url)
            prompt_text = body["contents"][0]["parts"][0]["text"]
            marker = "INPUT_EVIDENCE:\n"
            idx = prompt_text.rfind(marker)
            ctx = json.loads(prompt_text[idx + len(marker) :])
            stage = "reflection" if "DRAFT_DECISION:" in prompt_text else "initial"
            return build_dry_run_gemini_response(prompt_text, ctx, stage=stage)

        gate = PITDataGate(
            store=self.store,
            run_id="spy-gemini-reflection",
            as_of_time="2025-10-15T09:00:00Z",
            window_bounds=self.bounds,
            allow_held_out=False,
        )
        agent = GeminiStockAgent(
            model="gemini-2.5-flash",
            config_name="gemini-2.5-flash-single-reflection",
            enable_single_reflection=True,
            transport=spy_transport,
        )
        dec = agent.decide(gate, "TECH_A")

        self.assertEqual(len(captured_urls), 2)
        for u in captured_urls:
            self.assertTrue(
                u.startswith(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
                )
            )
        self.assertGreater(dec.prompt_tokens, 0)
        self.assertGreater(dec.completion_tokens, 0)
        self.assertEqual(dec.model_version, "gemini-2.5-flash-single-reflection")
        # Must NOT cite future Q3 filing disclosed 2025-10-28
        self.assertNotIn("filing:TECH_A:2025Q3:rev_yoy", dec.cited_evidence_ids)

    def test_three_config_dry_run_benchmark_records_tokens_latency_cost_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report = run_gemini_multi_config_benchmark(
                store=self.store,
                bounds=self.bounds,
                window_mode="validation",
                configs=DEFAULT_GEMINI_CONFIG_ORDER,
                rebalance_step=2,
                horizon_bars=1,
                allow_held_out=False,
                dry_run=True,
                report_dir=tmpdir,
            )

            self.assertEqual(report["mode"], "dry_run")
            self.assertIn("generativelanguage.googleapis.com", report["provider"])
            self.assertEqual(set(report["configs"].keys()), set(DEFAULT_GEMINI_CONFIG_ORDER))
            self.assertEqual(len(report["cost_vs_performance"]), 3)

            base = report["configs"]["gemini-2.5-flash-base"]
            refl = report["configs"]["gemini-2.5-flash-single-reflection"]
            rsi = report["configs"]["gemini-2.5-flash-rsi-memory"]

            # All 3 configs must have 0 leakage and perfect deterministic evidence audit
            for cfg in (base, refl, rsi):
                self.assertEqual(cfg["evidence_audit"]["leakage_violations"], 0)
                self.assertEqual(cfg["evidence_audit"]["avg_process_score"], 1.0)
                self.assertEqual(cfg["evidence_audit"]["evidence_pass_rate"], 1.0)
                self.assertGreater(cfg["token_usage"]["total_tokens"], 0)
                self.assertGreaterEqual(cfg["latency"]["avg_latency_ms"], 0.0)
                self.assertGreaterEqual(cfg["latency"]["p95_latency_ms"], 0.0)
                self.assertGreater(cfg["cost_breakdown"]["estimated_cost_usd"], 0.0)

            # Single-reflection (2 calls) must consume more tokens than rsi-memory & base (1 call)
            self.assertGreater(
                refl["token_usage"]["total_tokens"], rsi["token_usage"]["total_tokens"]
            )
            self.assertGreater(
                rsi["token_usage"]["total_tokens"], base["token_usage"]["total_tokens"]
            )

            # Reports persisted cleanly
            self.assertTrue((Path(tmpdir) / "gemini_benchmark_report.json").exists())
            self.assertTrue((Path(tmpdir) / "gemini_benchmark_report.md").exists())

    def test_benchmark_blocks_held_out_without_explicit_flag(self) -> None:
        with self.assertRaises(HeldOutAccessError):
            run_gemini_multi_config_benchmark(
                store=self.store,
                bounds=self.bounds,
                window_mode="held_out",
                configs=("gemini-2.5-flash-base",),
                rebalance_step=2,
                horizon_bars=1,
                allow_held_out=False,
                dry_run=True,
            )

    def test_cost_estimator_matches_google_gemini_rates(self) -> None:
        # 1M input ($0.15) + 1M output ($0.60) = $0.75 for gemini-2.5-flash
        self.assertAlmostEqual(
            estimate_gemini_cost_usd("gemini-2.5-flash", 1_000_000, 1_000_000), 0.75, places=6
        )


if __name__ == "__main__":
    unittest.main()

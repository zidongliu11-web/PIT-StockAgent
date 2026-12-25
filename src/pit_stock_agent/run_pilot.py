"""CLI entry point for reproducible Topic 4.2 pilot evaluation & RSI gate demo."""

from __future__ import annotations

import argparse
import json
from typing import List

from pit_stock_agent.evaluator import DeterministicEvaluator
from pit_stock_agent.gemini_agent import (
    GeminiStockAgent,
    RuleBaselineAgent,
    StrategyMemoryConfig,
    decide_rsi_gate,
)
from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.schemas import AgentDecision, EvaluationSummary, WindowBounds, WindowMode


def run_window(
    store: PITStore,
    bounds: WindowBounds,
    agent: RuleBaselineAgent | GeminiStockAgent,
    window_mode: WindowMode,
    run_id: str,
    allow_held_out: bool = False,
) -> EvaluationSummary:
    if window_mode == "evolution":
        start, end = bounds.evolution_start, bounds.evolution_end
    elif window_mode == "validation":
        start, end = bounds.validation_start, bounds.validation_end
    else:
        start, end = bounds.held_out_start, bounds.held_out_end

    dates = store.list_trade_dates(start, end)
    tickers = store.list_tickers()
    decisions: List[AgentDecision] = []

    for d in dates:
        as_of = f"{d}T09:00:00Z"  # Pre-open decision: same-day close & post-close news isolated
        gate = PITDataGate(
            store=store,
            run_id=run_id,
            as_of_time=as_of,
            window_bounds=bounds,
            allow_held_out=allow_held_out,
            max_calls=30,
        )
        for t in tickers:
            decisions.append(agent.decide(gate, t))

    evaluator = DeterministicEvaluator(store=store, horizon_bars=1, cost_bps=15.0)
    return evaluator.evaluate(
        run_id=run_id,
        decisions=decisions,
        window_mode=window_mode,
        model_version=decisions[0].model_version,
        rsi_round=decisions[0].rsi_round,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="PIT-StockAgent Pilot Runner (Topic 4.2)")
    parser.add_argument("--agent", choices=["rule", "gemini"], default="rule")
    parser.add_argument("--model", default="gemini-2.5-flash")
    args = parser.parse_args()

    store = PITStore(":memory:")
    bounds = seed_pilot_store(store)

    if args.agent == "gemini":
        agent = GeminiStockAgent(model=args.model, rsi_round=0)
        summary = run_window(store, bounds, agent, "validation", run_id="gemini-val-r0")
        print(json.dumps(summary.model_dump(exclude={"decision_audits"}), indent=2, ensure_ascii=False))
        return

    # Deterministic offline demo: Baseline (v0) -> Candidate RSI (v1) -> Validation Gate -> Frozen Held-Out
    v0 = StrategyMemoryConfig(version_id="v0-baseline", momentum_lookback=3, momentum_weight=0.6)
    v1 = StrategyMemoryConfig(version_id="v1-rsi-short-mom", momentum_lookback=1, momentum_weight=0.75)

    val_v0 = run_window(store, bounds, RuleBaselineAgent(v0, rsi_round=0), "validation", run_id="rule-val-v0")
    val_v1 = run_window(store, bounds, RuleBaselineAgent(v1, rsi_round=1), "validation", run_id="rule-val-v1")

    chosen_cfg, status = decide_rsi_gate(
        store=store,
        parent_cfg=v0,
        candidate_cfg=v1,
        parent_val=val_v0,
        candidate_val=val_v1,
        rsi_round=1,
        proposal_summary="Shorten momentum lookback from 3d to 1d based on evolution window lag attribution.",
    )

    held_out = run_window(
        store,
        bounds,
        RuleBaselineAgent(chosen_cfg, rsi_round=1 if status == "accepted" else 0),
        "held_out",
        run_id="rule-heldout-final",
        allow_held_out=True,
    )

    report = {
        "validation_v0": val_v0.model_dump(exclude={"decision_audits"}),
        "validation_v1": val_v1.model_dump(exclude={"decision_audits"}),
        "rsi_gate_decision": {"status": status, "selected_version": chosen_cfg.version_id},
        "frozen_held_out_eval": held_out.model_dump(exclude={"decision_audits"}),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

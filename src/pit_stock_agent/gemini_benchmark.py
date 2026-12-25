"""Multi-Config Pure-Google Gemini Benchmark Runner.

Evaluates 3 distinct pure-Google Gemini configurations strictly through `PITDataGate`:
  1. `gemini-2.5-flash-base`              - single-pass PIT evidence reasoning
  2. `gemini-2.5-flash-single-reflection` - two-step intra-turn critique (no cross-period persistence)
  3. `gemini-2.5-flash-rsi-memory`        - single-pass augmented with evolution-distilled RSI memory

Records exact token usage, latency distribution (avg & p95), deterministic evidence audit
score, and full cost-vs-performance breakdown. Includes a deterministic `--dry-run` mode
for reproducible CI testing without requiring an API key.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pit_stock_agent.data_ingestion import REAL_WINDOWS
from pit_stock_agent.evaluator import DeterministicEvaluator
from pit_stock_agent.gemini_agent import GeminiStockAgent, estimate_gemini_cost_usd
from pit_stock_agent.pilot_data import seed_pilot_store
from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.rsi_engine import (
    EpisodicMemory,
    RSISkillConfig,
    ResearchAgent,
    attribute_evolution_errors,
    attribute_regime_errors,
    evaluate_arm_on_window,
)
from pit_stock_agent.schemas import AgentDecision, EvaluationSummary, WindowBounds, WindowMode


@dataclass(frozen=True)
class GeminiConfigSpec:
    config_id: str
    model: str
    enable_single_reflection: bool
    use_rsi_memory: bool
    rsi_round: int
    description: str


GEMINI_CONFIG_SPECS: Dict[str, GeminiConfigSpec] = {
    "gemini-2.5-flash-base": GeminiConfigSpec(
        config_id="gemini-2.5-flash-base",
        model="gemini-2.5-flash",
        enable_single_reflection=False,
        use_rsi_memory=False,
        rsi_round=0,
        description="Pure Google Gemini 2.5 Flash single-pass PIT decision baseline.",
    ),
    "gemini-2.5-flash-single-reflection": GeminiConfigSpec(
        config_id="gemini-2.5-flash-single-reflection",
        model="gemini-2.5-flash",
        enable_single_reflection=True,
        use_rsi_memory=False,
        rsi_round=0,
        description="Pure Google Gemini 2.5 Flash with 2-step intra-turn reflection (no cross-period memory).",
    ),
    "gemini-2.5-flash-rsi-memory": GeminiConfigSpec(
        config_id="gemini-2.5-flash-rsi-memory",
        model="gemini-2.5-flash",
        enable_single_reflection=False,
        use_rsi_memory=True,
        rsi_round=3,
        description="Pure Google Gemini 2.5 Flash augmented with evolution-distilled sector & volatility-regime RSI memory.",
    ),
}

DEFAULT_GEMINI_CONFIG_ORDER: Tuple[str, ...] = (
    "gemini-2.5-flash-base",
    "gemini-2.5-flash-single-reflection",
    "gemini-2.5-flash-rsi-memory",
)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    sv = sorted(values)
    idx = min(len(sv) - 1, max(0, math.ceil((pct / 100.0) * len(sv)) - 1))
    return float(sv[idx])


def distill_evolution_rsi_memory(
    store: PITStore,
    bounds: WindowBounds,
    rebalance_step: int = 5,
    horizon_bars: int = 5,
) -> Tuple[str, Dict[str, Any]]:
    """Distill structured sector & volatility-regime RSI memory strictly from `evolution`."""
    base_agent = ResearchAgent(
        skill=RSISkillConfig(),
        memory=EpisodicMemory(),
        model_tag="evo-distill",
        rsi_round=0,
    )
    _, evo_decisions, _ = evaluate_arm_on_window(
        store=store,
        bounds=bounds,
        agent=base_agent,
        window_mode="evolution",
        run_id="gemini-evo-memory-distill",
        rebalance_step=rebalance_step,
        horizon_bars=horizon_bars,
        allow_held_out=False,
    )
    sector_attr = attribute_evolution_errors(store, evo_decisions, horizon_bars=horizon_bars)
    regime_attr = attribute_regime_errors(
        store=store,
        bounds=bounds,
        decisions=evo_decisions,
        window_mode="evolution",
        horizon_bars=horizon_bars,
    )

    sector_risk_scale = {
        sec: (0.65 if acc < 0.45 else 1.0)
        for sec, acc in sorted(sector_attr.sector_accuracy.items())
    }
    memory_struct: Dict[str, Any] = {
        "source_window": "evolution",
        "sector_accuracy": sector_attr.sector_accuracy,
        "sector_risk_scale": sector_risk_scale,
        "vol_regime_threshold": regime_attr.calibrated_vol_threshold,
        "regime_risk_scale": regime_attr.recommended_regime_risk_scale,
        "regime_momentum_scale": regime_attr.recommended_regime_momentum_scale,
        "lessons": [
            f"Prioritize verified quarterly fundamentals (revenue_yoy, net_profit_yoy, roe) over noisy short-term spikes.",
            f"Evolution sector risk damping: {sector_risk_scale}.",
            regime_attr.summary_lesson,
        ],
    }
    memory_prompt = (
        "PERSISTENT_RSI_MEMORY (distilled strictly from evolution window; never held_out):\n"
        + "\n".join(f"- {line}" for line in memory_struct["lessons"])
    )
    return memory_prompt, memory_struct


def run_single_gemini_config(
    store: PITStore,
    bounds: WindowBounds,
    spec: GeminiConfigSpec,
    window_mode: WindowMode,
    *,
    rebalance_step: int = 5,
    horizon_bars: int = 5,
    max_dates: Optional[int] = None,
    max_tickers: Optional[int] = None,
    allow_held_out: bool = False,
    dry_run: bool = False,
    api_key: Optional[str] = None,
    memory_prompt: str = "",
    memory_struct: Optional[Dict[str, Any]] = None,
    transport: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run one pure-Google Gemini configuration strictly through `PITDataGate`."""
    if window_mode == "evolution":
        start, end = bounds.evolution_start, bounds.evolution_end
    elif window_mode == "validation":
        start, end = bounds.validation_start, bounds.validation_end
    else:
        start, end = bounds.held_out_start, bounds.held_out_end

    all_dates = store.list_trade_dates(start, end)
    rebal_dates = all_dates[::rebalance_step]
    if max_dates is not None and max_dates > 0:
        rebal_dates = rebal_dates[:max_dates]

    tickers = store.list_tickers()
    if max_tickers is not None and max_tickers > 0:
        tickers = tickers[:max_tickers]

    if not rebal_dates or not tickers:
        raise ValueError(f"No dates or tickers available in window={window_mode}")

    agent = GeminiStockAgent(
        model=spec.model,
        api_key=api_key,
        rsi_round=spec.rsi_round,
        memory_prompt=memory_prompt if spec.use_rsi_memory else "",
        config_name=spec.config_id,
        enable_single_reflection=spec.enable_single_reflection,
        dry_run=dry_run,
        rsi_memory_struct=memory_struct if spec.use_rsi_memory else None,
        transport=transport,
    )

    run_id = f"gemini-bench-{spec.config_id}-{window_mode}"
    decisions: List[AgentDecision] = []

    for d in rebal_dates:
        as_of = f"{d}T01:00:00Z"
        gate = PITDataGate(
            store=store,
            run_id=run_id,
            as_of_time=as_of,
            window_bounds=bounds,
            allow_held_out=allow_held_out,
            max_calls=len(tickers) * 4 + 10,
        )
        for t in tickers:
            decisions.append(agent.decide(gate, t))

    evaluator = DeterministicEvaluator(
        store=store,
        horizon_bars=horizon_bars,
        cost_bps=15.0,
        flat_band=0.012 if horizon_bars >= 5 else 0.002,
    )
    summary: EvaluationSummary = evaluator.evaluate(
        run_id=run_id,
        decisions=decisions,
        window_mode=window_mode,
        model_version=spec.config_id,
        rsi_round=spec.rsi_round,
    )

    prompt_tokens = sum(d.prompt_tokens for d in decisions)
    completion_tokens = sum(d.completion_tokens for d in decisions)
    total_tokens = prompt_tokens + completion_tokens
    latencies = [d.latency_ms for d in decisions]
    total_latency_ms = round(sum(latencies), 2)
    avg_latency_ms = round(total_latency_ms / len(latencies), 2)
    p95_latency_ms = round(_percentile(latencies, 95.0), 2)
    est_cost_usd = estimate_gemini_cost_usd(spec.model, prompt_tokens, completion_tokens)
    cost_per_1k = round((est_cost_usd / len(decisions)) * 1000.0, 6)
    sharpe_per_10k_tokens = (
        round(summary.annualized_sharpe / (total_tokens / 10_000.0), 4)
        if total_tokens > 0
        else 0.0
    )

    return {
        "config": asdict(spec),
        "mode": "dry_run" if dry_run else "live_google_gemini_api",
        "num_dates": len(rebal_dates),
        "num_tickers": len(tickers),
        "metrics": summary.model_dump(exclude={"decision_audits"}),
        "token_usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "avg_tokens_per_decision": round(total_tokens / len(decisions), 2),
        },
        "latency": {
            "total_latency_ms": total_latency_ms,
            "avg_latency_ms": avg_latency_ms,
            "p95_latency_ms": p95_latency_ms,
        },
        "cost_breakdown": {
            "model": spec.model,
            "estimated_cost_usd": est_cost_usd,
            "cost_per_1k_decisions_usd": cost_per_1k,
            "sharpe_per_10k_tokens": sharpe_per_10k_tokens,
        },
        "evidence_audit": {
            "avg_process_score": summary.avg_process_score,
            "evidence_pass_rate": summary.evidence_pass_rate,
            "leakage_violations": summary.leakage_violations,
        },
    }


def run_gemini_multi_config_benchmark(
    store: PITStore,
    bounds: WindowBounds,
    *,
    window_mode: WindowMode = "validation",
    configs: Sequence[str] = DEFAULT_GEMINI_CONFIG_ORDER,
    rebalance_step: int = 5,
    horizon_bars: int = 5,
    max_dates: Optional[int] = None,
    max_tickers: Optional[int] = None,
    allow_held_out: bool = False,
    dry_run: bool = False,
    api_key: Optional[str] = None,
    report_dir: Optional[str | Path] = None,
    transport: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run 3-config pure-Google Gemini benchmark & compute cost-vs-performance breakdown."""
    for cid in configs:
        if cid not in GEMINI_CONFIG_SPECS:
            raise ValueError(f"Unknown Gemini benchmark config: {cid!r}")

    memory_prompt = ""
    memory_struct: Optional[Dict[str, Any]] = None
    if any(GEMINI_CONFIG_SPECS[c].use_rsi_memory for c in configs):
        memory_prompt, memory_struct = distill_evolution_rsi_memory(
            store=store,
            bounds=bounds,
            rebalance_step=rebalance_step,
            horizon_bars=horizon_bars,
        )

    config_results: Dict[str, Dict[str, Any]] = {}
    for cid in configs:
        spec = GEMINI_CONFIG_SPECS[cid]
        config_results[cid] = run_single_gemini_config(
            store=store,
            bounds=bounds,
            spec=spec,
            window_mode=window_mode,
            rebalance_step=rebalance_step,
            horizon_bars=horizon_bars,
            max_dates=max_dates,
            max_tickers=max_tickers,
            allow_held_out=allow_held_out,
            dry_run=dry_run,
            api_key=api_key,
            memory_prompt=memory_prompt,
            memory_struct=memory_struct,
            transport=transport,
        )

    # Cost-vs-performance relative comparison against base config
    base_res = config_results.get("gemini-2.5-flash-base")
    cost_vs_perf: List[Dict[str, Any]] = []
    for cid, res in config_results.items():
        m = res["metrics"]
        tok = res["token_usage"]["total_tokens"]
        cost = res["cost_breakdown"]["estimated_cost_usd"]
        base_tok = base_res["token_usage"]["total_tokens"] if base_res else tok
        base_cost = base_res["cost_breakdown"]["estimated_cost_usd"] if base_res else cost
        base_sharpe = base_res["metrics"]["annualized_sharpe"] if base_res else m["annualized_sharpe"]
        base_dd = base_res["metrics"]["max_drawdown"] if base_res else m["max_drawdown"]

        cost_vs_perf.append(
            {
                "config_id": cid,
                "direction_accuracy": m["direction_accuracy"],
                "rank_ic_spearman": m["rank_ic_spearman"],
                "annualized_sharpe": m["annualized_sharpe"],
                "max_drawdown": m["max_drawdown"],
                "avg_process_score": m["avg_process_score"],
                "leakage_violations": m["leakage_violations"],
                "total_tokens": tok,
                "token_ratio_vs_base": round(tok / base_tok, 3) if base_tok > 0 else 1.0,
                "estimated_cost_usd": cost,
                "cost_ratio_vs_base": round(cost / base_cost, 3) if base_cost > 0 else 1.0,
                "delta_sharpe_vs_base": round(m["annualized_sharpe"] - base_sharpe, 4),
                "delta_max_dd_vs_base": round(m["max_drawdown"] - base_dd, 4),
                "avg_latency_ms": res["latency"]["avg_latency_ms"],
                "sharpe_per_10k_tokens": res["cost_breakdown"]["sharpe_per_10k_tokens"],
            }
        )

    report: Dict[str, Any] = {
        "provider": "Google Gemini API (generativelanguage.googleapis.com)",
        "mode": "dry_run" if dry_run else "live_google_gemini_api",
        "window_mode": window_mode,
        "windows": bounds.model_dump(),
        "rsi_memory_distilled": memory_struct,
        "configs": config_results,
        "cost_vs_performance": cost_vs_perf,
    }

    if report_dir is not None:
        rdir = Path(report_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        (rdir / "gemini_benchmark_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        md = _render_markdown(report)
        (rdir / "gemini_benchmark_report.md").write_text(md, encoding="utf-8")

    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Pure-Google Gemini Multi-Config Benchmark Report",
        "",
        f"- **Provider**: `{report['provider']}`",
        f"- **Execution Mode**: `{report['mode']}`",
        f"- **Evaluation Window**: `{report['window_mode']}`",
        "",
        "| Config | DirAcc | RankIC | Sharpe | MaxDD | ProcessScore | Leakage | Total Tokens | Token Ratio | Est. Cost (USD) | Avg Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["cost_vs_performance"]:
        lines.append(
            f"| `{row['config_id']}` | {row['direction_accuracy']:.2%} | {row['rank_ic_spearman']} | "
            f"{row['annualized_sharpe']:+.2f} | {row['max_drawdown']:.2%} | {row['avg_process_score']:.2f} | "
            f"{row['leakage_violations']} | {row['total_tokens']} | {row['token_ratio_vs_base']:.2f}x | "
            f"${row['estimated_cost_usd']:.6f} | {row['avg_latency_ms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 3-Config Pure-Google Gemini Benchmark strictly via PITDataGate."
    )
    parser.add_argument("--db", default="data/pit_market.db", help="Path to PIT SQLite database")
    parser.add_argument("--pilot", action="store_true", help="Use in-memory synthetic pilot dataset")
    parser.add_argument(
        "--window",
        choices=["evolution", "validation", "held_out"],
        default="validation",
        help="Target evaluation window",
    )
    parser.add_argument(
        "--allow-held-out",
        action="store_true",
        help="Explicitly unlock frozen held_out window evaluation",
    )
    parser.add_argument("--max-dates", type=int, default=None, help="Optional cap on rebalance dates")
    parser.add_argument("--max-tickers", type=int, default=None, help="Optional cap on tickers")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic mock Google Gemini responses without requiring GEMINI_API_KEY",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="Directory to write gemini_benchmark_report.{json,md}",
    )
    args = parser.parse_args()

    if args.pilot:
        store = PITStore(":memory:")
        bounds = seed_pilot_store(store)
        rebal_step, horizon = 2, 1
    else:
        store = PITStore(args.db)
        bounds = REAL_WINDOWS
        rebal_step, horizon = 5, 5

    try:
        report = run_gemini_multi_config_benchmark(
            store=store,
            bounds=bounds,
            window_mode=args.window,
            rebalance_step=rebal_step,
            horizon_bars=horizon,
            max_dates=args.max_dates,
            max_tickers=args.max_tickers,
            allow_held_out=args.allow_held_out,
            dry_run=args.dry_run,
            report_dir=args.report_dir,
        )
    finally:
        store.close()

    for row in report["cost_vs_performance"]:
        print(
            f"{row['config_id']:36s} | Sharpe={row['annualized_sharpe']:+6.2f} "
            f"DirAcc={row['direction_accuracy']:.2%} MaxDD={row['max_drawdown']:.2%} "
            f"Proc={row['avg_process_score']:.2f} Leak={row['leakage_violations']} "
            f"Tok={row['total_tokens']:7d} ({row['token_ratio_vs_base']:.2f}x) "
            f"Cost=${row['estimated_cost_usd']:.5f}"
        )


if __name__ == "__main__":
    main()

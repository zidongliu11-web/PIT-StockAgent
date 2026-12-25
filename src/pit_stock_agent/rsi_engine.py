"""Controlled 3-Round Recursive Self-Improvement (RSI) & 5-Way Ablation Engine.

Implements Topic 4.2's core research protocol:
1. Strict separation between:
   - no_update (Base v0)
   - single_turn_reflection_only (intra-step critique WITHOUT cross-period persistence; NOT RSI)
   - memory_only (persistent sector/ticker failure memory, fixed skill weights)
   - skill_only (persistent skill evolution across 3 rounds, no episodic memory)
   - full_rsi_3rounds (joint Memory + Skill evolution with validation gate & rollback)
2. Structured error attribution strictly on `evolution` window.
3. Validation gate strictly on `validation` window (accept iff 0 leakage + process_score >= parent
   + composite objective strictly improves; otherwise automatic rollback).
4. Final frozen evaluation on untouched `held_out` window (including regime-shift & failure reporting).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

from pit_stock_agent.data_ingestion import REAL_WINDOWS, TICKER_META
from pit_stock_agent.evaluator import DeterministicEvaluator
from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.schemas import (
    AgentDecision,
    CitedMetric,
    EvaluationSummary,
    WindowBounds,
    WindowMode,
)


AblationArm = Literal[
    "no_update",
    "single_turn_reflection_only",
    "memory_only",
    "skill_only",
    "full_rsi_3rounds",
]


@dataclass
class RSISkillConfig:
    """Structured Skill parameters governing signal extraction & sizing."""

    version_id: str = "skill-v0"
    momentum_lookback: int = 5
    mean_reversion_lookback: int = 20
    momentum_weight: float = 0.45
    reversion_weight: float = 0.0
    fundamental_weight: float = 0.35
    notice_weight: float = 0.20
    vol_cap_threshold: float = 0.035  # Daily realized vol above this damps position size
    min_signal_threshold: float = 0.008
    max_single_weight: float = 0.15


@dataclass
class EpisodicMemory:
    """Persistent cross-period Memory distilled from evolution-window error attribution."""

    version_id: str = "mem-v0"
    # Sector-level momentum polarity (+1 trend-following, -1 mean-reverting) & risk damper (0.3..1.0)
    sector_momentum_sign: Dict[str, float] = field(default_factory=dict)
    sector_risk_scale: Dict[str, float] = field(default_factory=dict)
    lessons: List[str] = field(default_factory=list)


@dataclass
class AttributionStats:
    total_decisions: int
    wrong_direction_count: int
    sector_accuracy: Dict[str, float]
    sector_mom_corr: Dict[str, float]
    sector_high_vol_loss_rate: Dict[str, float]
    top_failure_cases: List[Dict[str, object]]


def _sample_rebalance_dates(all_dates: List[str], step: int = 5) -> List[str]:
    """Weekly rebalance schedule (every `step` trading days) to avoid noisy daily churn."""
    return all_dates[::step]


class ResearchAgent:
    """Multi-factor + PIT Filing + Public Notice Research Agent with optional single-turn reflection."""

    def __init__(
        self,
        skill: RSISkillConfig,
        memory: EpisodicMemory,
        model_tag: str,
        rsi_round: int = 0,
        single_turn_reflection: bool = False,
    ) -> None:
        self.skill = skill
        self.memory = memory
        self.model_tag = model_tag
        self.rsi_round = rsi_round
        self.single_turn_reflection = single_turn_reflection

    def decide(self, gate: PITDataGate, ticker: str) -> AgentDecision:
        t0 = time.perf_counter()
        lookback = max(self.skill.momentum_lookback, self.skill.mean_reversion_lookback, 22)
        bars = gate.get_bars(ticker, limit=lookback + 2)
        filings = gate.get_filings(ticker, limit=6)
        notices = gate.get_news(ticker, limit=6)

        sector = bars[-1].sector if bars else (TICKER_META[ticker].sector if ticker in TICKER_META else "未知")
        cited_ids: List[str] = []
        cited_metrics: List[CitedMetric] = []

        # 1. Price momentum, mean-reversion, and realized volatility
        mom_ret = 0.0
        rev_score = 0.0
        daily_vol = 0.02
        if len(bars) >= self.skill.momentum_lookback + 1:
            latest = bars[-1]
            prev = bars[-(self.skill.momentum_lookback + 1)]
            mom_ret = (latest.close - prev.close) / prev.close
            cited_ids.extend([prev.evidence_id, latest.evidence_id])
            cited_metrics.append(
                CitedMetric(evidence_id=latest.evidence_id, metric_name="close", claimed_value=latest.close)
            )
            rets = [
                (bars[i].close - bars[i - 1].close) / bars[i - 1].close
                for i in range(max(1, len(bars) - 15), len(bars))
            ]
            if len(rets) >= 2:
                m_r = sum(rets) / len(rets)
                daily_vol = math.sqrt(sum((r - m_r) ** 2 for r in rets) / (len(rets) - 1))
        elif bars:
            cited_ids.append(bars[-1].evidence_id)

        if len(bars) >= self.skill.mean_reversion_lookback + 1:
            ma_n = sum(b.close for b in bars[-self.skill.mean_reversion_lookback :]) / self.skill.mean_reversion_lookback
            if ma_n > 0:
                rev_score = -(bars[-1].close - ma_n) / ma_n  # Positive when oversold below MA

        # 2. Latest verified quarterly filings (strictly PIT-filtered by gate!)
        rev_yoy = 0.0
        profit_yoy = 0.0
        roe = 0.0
        seen_metric: set[str] = set()
        for f in filings:
            if f.metric_name in seen_metric:
                continue
            seen_metric.add(f.metric_name)
            cited_ids.append(f.evidence_id)
            cited_metrics.append(
                CitedMetric(
                    evidence_id=f.evidence_id,
                    metric_name=f.metric_name,
                    claimed_value=f.metric_value,
                )
            )
            if f.metric_name == "revenue_yoy":
                rev_yoy = max(-0.8, min(1.0, f.metric_value))
            elif f.metric_name == "net_profit_yoy":
                profit_yoy = max(-0.8, min(1.0, f.metric_value))
            elif f.metric_name == "roe":
                roe = max(-0.3, min(0.5, f.metric_value))

        fund_score = 0.45 * rev_yoy + 0.35 * profit_yoy + 0.20 * roe

        # 3. Recent public corporate notices (last 14 days only)
        notice_score = 0.0
        if notices:
            for n in notices[:3]:
                cited_ids.append(n.evidence_id)
                notice_score += {"positive": 0.015, "negative": -0.02, "neutral": 0.0}[n.sentiment_hint]

        # Apply persistent episodic memory (sector momentum polarity & risk scaling)
        mom_sign = self.memory.sector_momentum_sign.get(sector, 1.0)
        risk_scale = self.memory.sector_risk_scale.get(sector, 1.0)

        composite = (
            self.skill.momentum_weight * (mom_sign * mom_ret)
            + self.skill.reversion_weight * rev_score
            + self.skill.fundamental_weight * (fund_score * 0.12)
            + self.skill.notice_weight * notice_score
        )

        # Single-turn reflection (intra-step consistency check ONLY; does NOT persist across periods)
        reflection_note = ""
        if self.single_turn_reflection:
            if composite > 0 and fund_score < -0.10:
                composite *= 0.55
                reflection_note = " [Single-turn reflection: damped bullish signal due to negative earnings growth]"
            elif composite < 0 and fund_score > 0.20:
                composite *= 0.55
                reflection_note = " [Single-turn reflection: damped bearish signal due to strong earnings growth]"
            if daily_vol > self.skill.vol_cap_threshold:
                composite *= 0.7
                reflection_note += " [Single-turn reflection: high vol damp]"

        if composite > self.skill.min_signal_threshold:
            direction = "up"
        elif composite < -self.skill.min_signal_threshold:
            direction = "down"
        else:
            direction = "flat"

        raw_conf = min(0.95, max(0.10, abs(composite) * 14.0))
        vol_damp = 0.65 if daily_vol > self.skill.vol_cap_threshold else 1.0
        eff_weight = min(self.skill.max_single_weight, raw_conf * self.skill.max_single_weight * vol_damp * risk_scale)
        target_weight = round(eff_weight, 4) if direction == "up" else (-round(eff_weight, 4) if direction == "down" else 0.0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        reasoning = (
            f"[{sector}/{ticker} @ {gate.as_of_time}] "
            f"{self.skill.momentum_lookback}d_mom={mom_ret:+.4f} (sign={mom_sign:+.0f}), "
            f"rev20={rev_score:+.4f}, fund_composite={fund_score:+.4f} "
            f"(rev_yoy={rev_yoy:+.2%}, np_yoy={profit_yoy:+.2%}, roe={roe:+.2%}), "
            f"notice={notice_score:+.4f}, vol={daily_vol:.4f} -> score={composite:+.4f} ({direction})."
            f"{reflection_note}"
        )

        return AgentDecision(
            ticker=ticker,
            decision_date=gate.as_of_date,
            as_of_time=gate.as_of_time,
            direction=direction,  # type: ignore[arg-type]
            confidence=round(raw_conf, 4),
            target_weight=target_weight,
            cited_evidence_ids=list(dict.fromkeys(cited_ids)),
            cited_metrics=cited_metrics,
            reasoning_chain=reasoning,
            model_version=self.model_tag,
            rsi_round=self.rsi_round,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=round(elapsed_ms, 3),
        )


def evaluate_arm_on_window(
    store: PITStore,
    bounds: WindowBounds,
    agent: ResearchAgent,
    window_mode: WindowMode,
    run_id: str,
    rebalance_step: int = 5,
    horizon_bars: int = 5,
    allow_held_out: bool = False,
) -> Tuple[EvaluationSummary, List[AgentDecision], List[Dict[str, object]]]:
    if window_mode == "evolution":
        start, end = bounds.evolution_start, bounds.evolution_end
    elif window_mode == "validation":
        start, end = bounds.validation_start, bounds.validation_end
    else:
        start, end = bounds.held_out_start, bounds.held_out_end

    all_dates = store.list_trade_dates(start, end)
    rebal_dates = _sample_rebalance_dates(all_dates, step=rebalance_step)
    tickers = store.list_tickers()
    decisions: List[AgentDecision] = []

    for d in rebal_dates:
        # 09:00 CST = 01:00 UTC pre-open decision -> strictly before 09:30 open & 15:30 bar close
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
    summary = evaluator.evaluate(
        run_id=run_id,
        decisions=decisions,
        window_mode=window_mode,
        model_version=agent.model_tag,
        rsi_round=agent.rsi_round,
    )

    # Also build period equity curve for interactive dashboard & report
    by_date: Dict[str, List[Tuple[AgentDecision, float]]] = defaultdict(list)
    for dec in decisions:
        fwd = store.get_forward_return(dec.ticker, dec.decision_date, horizon_bars=horizon_bars)
        if fwd is not None:
            by_date[dec.decision_date].append((dec, fwd))

    equity_curve: List[Dict[str, object]] = []
    equity = 1.0
    peak = 1.0
    prev_w: Dict[str, float] = {}
    for dt in sorted(by_date.keys()):
        items = by_date[dt]
        gross_exp = sum(abs(d.target_weight) for d, _ in items)
        scale = (1.0 / gross_exp) if gross_exp > 1.0 else 1.0
        cur_w = {d.ticker: d.target_weight * scale for d, _ in items}
        gross_r = sum(cur_w[d.ticker] * r for d, r in items)
        turnover = sum(abs(cur_w.get(k, 0.0) - prev_w.get(k, 0.0)) for k in (set(cur_w) | set(prev_w)))
        net_r = gross_r - turnover * (15.0 / 10000.0)
        equity *= 1.0 + net_r
        peak = max(peak, equity)
        dd = (peak - equity) / peak if peak > 0 else 0.0
        equity_curve.append(
            {
                "date": dt,
                "period_net_return": round(net_r, 5),
                "equity": round(equity, 5),
                "drawdown": round(dd, 5),
            }
        )
        prev_w = cur_w

    return summary, decisions, equity_curve


def attribute_evolution_errors(
    store: PITStore,
    decisions: List[AgentDecision],
    horizon_bars: int = 5,
) -> AttributionStats:
    """Analyze prediction failures strictly on evolution window to propose Memory/Skill updates."""
    sector_hits: Dict[str, List[int]] = defaultdict(list)
    sector_mom_prod: Dict[str, List[float]] = defaultdict(list)
    sector_high_vol_wrong: Dict[str, List[int]] = defaultdict(list)
    failures: List[Dict[str, object]] = []
    wrong = 0

    for d in decisions:
        fwd = store.get_forward_return(d.ticker, d.decision_date, horizon_bars=horizon_bars)
        if fwd is None:
            continue
        sector = TICKER_META[d.ticker].sector if d.ticker in TICKER_META else "未知"
        hit = int((d.direction == "up" and fwd > 0) or (d.direction == "down" and fwd < 0) or (d.direction == "flat" and abs(fwd) <= 0.002))
        sector_hits[sector].append(hit)

        # Infer realized momentum continuation vs reversal in this sector
        rows = store.conn.execute(
            """
            SELECT close FROM bars
            WHERE ticker = ? AND trade_date < ?
            ORDER BY trade_date DESC LIMIT 6
            """,
            (d.ticker, d.decision_date),
        ).fetchall()
        if len(rows) >= 6:
            past_5d = (float(rows[0]["close"]) - float(rows[5]["close"])) / float(rows[5]["close"])
            sector_mom_prod[sector].append(past_5d * fwd)

        if not hit and d.direction != "flat":
            wrong += 1
            pnl_impact = d.target_weight * fwd
            sector_high_vol_wrong[sector].append(1)
            failures.append(
                {
                    "date": d.decision_date,
                    "ticker": d.ticker,
                    "sector": sector,
                    "predicted": d.direction,
                    "confidence": d.confidence,
                    "realized_5d_return": round(fwd, 4),
                    "weighted_impact": round(pnl_impact, 5),
                    "reason_excerpt": d.reasoning_chain[:160],
                }
            )
        else:
            sector_high_vol_wrong[sector].append(0)

    failures.sort(key=lambda x: float(x["weighted_impact"]))
    return AttributionStats(
        total_decisions=len(decisions),
        wrong_direction_count=wrong,
        sector_accuracy={
            s: round(sum(v) / len(v), 4) for s, v in sector_hits.items() if v
        },
        sector_mom_corr={
            s: round(sum(v) / len(v), 6) for s, v in sector_mom_prod.items() if v
        },
        sector_high_vol_loss_rate={
            s: round(sum(v) / len(v), 4) for s, v in sector_high_vol_wrong.items() if v
        },
        top_failure_cases=failures[:8],
    )


def _validation_objective(s: EvaluationSummary) -> float:
    """Composite validation objective (leak-free): balances RankIC, Sharpe, and Direction Acc."""
    rank_ic = s.rank_ic_spearman if s.rank_ic_spearman is not None else 0.0
    capped_sharpe = max(-3.0, min(5.0, s.annualized_sharpe)) / 5.0
    return 0.40 * capped_sharpe + 0.35 * rank_ic + 0.25 * (s.direction_accuracy - 0.5)


def run_controlled_rsi_rounds(
    store: PITStore,
    bounds: WindowBounds,
    arm: AblationArm,
    base_skill: RSISkillConfig,
    base_memory: EpisodicMemory,
) -> Tuple[RSISkillConfig, EpisodicMemory, List[Dict[str, object]], AttributionStats]:
    """Run 3 controlled RSI rounds with evolution attribution -> validation gate -> accept/rollback."""
    active_skill = RSISkillConfig(**asdict(base_skill))
    active_memory = EpisodicMemory(
        version_id=base_memory.version_id,
        sector_momentum_sign=dict(base_memory.sector_momentum_sign),
        sector_risk_scale=dict(base_memory.sector_risk_scale),
        lessons=list(base_memory.lessons),
    )

    val_base, _, _ = evaluate_arm_on_window(
        store,
        bounds,
        ResearchAgent(active_skill, active_memory, model_tag=f"{arm}:r0", rsi_round=0),
        "validation",
        run_id=f"{arm}-val-r0",
    )
    active_val = val_base
    history: List[Dict[str, object]] = []
    last_attr: Optional[AttributionStats] = None

    for r in (1, 2, 3):
        _, evo_decisions, _ = evaluate_arm_on_window(
            store,
            bounds,
            ResearchAgent(active_skill, active_memory, model_tag=f"{arm}:evo-r{r}", rsi_round=r - 1),
            "evolution",
            run_id=f"{arm}-evo-r{r}",
        )
        attr = attribute_evolution_errors(store, evo_decisions, horizon_bars=5)
        last_attr = attr

        cand_skill = RSISkillConfig(**asdict(active_skill))
        cand_memory = EpisodicMemory(
            version_id=f"{arm}-mem-r{r}",
            sector_momentum_sign=dict(active_memory.sector_momentum_sign),
            sector_risk_scale=dict(active_memory.sector_risk_scale),
            lessons=list(active_memory.lessons),
        )
        proposal_desc = ""

        # Round-specific structured hypothesis derived from evolution error attribution
        if r == 1:
            if arm in ("memory_only", "full_rsi_3rounds"):
                # Flip momentum polarity on sectors that exhibited mean-reversion in evolution
                flipped = []
                for sec, m_corr in attr.sector_mom_corr.items():
                    if m_corr < 0:
                        cand_memory.sector_momentum_sign[sec] = -1.0
                        flipped.append(sec)
                    else:
                        cand_memory.sector_momentum_sign[sec] = 1.0
                cand_memory.lessons.append(f"R1 sector polarity attribution: mean-reverting={flipped}")
                proposal_desc += f"Memory R1: set sector polarity (mean-reverting={flipped}). "
            if arm in ("skill_only", "full_rsi_3rounds"):
                cand_skill.version_id = f"{arm}-skill-r1"
                cand_skill.reversion_weight = 0.30
                cand_skill.momentum_weight = 0.20
                cand_skill.fundamental_weight = 0.40
                cand_skill.notice_weight = 0.10
                proposal_desc += "Skill R1: rebalance toward fundamentals (0.40) + 20d mean-reversion (0.30)."
        elif r == 2:
            if arm in ("memory_only", "full_rsi_3rounds"):
                damped = []
                for sec, acc in attr.sector_accuracy.items():
                    if acc < 0.45:
                        cand_memory.sector_risk_scale[sec] = 0.65
                        damped.append(sec)
                    else:
                        cand_memory.sector_risk_scale[sec] = 1.0
                cand_memory.lessons.append(f"R2 sector risk scaling: damped={damped}")
                proposal_desc += f"Memory R2: damp risk scale (0.65x) on weakest evolution sectors={damped}. "
            if arm in ("skill_only", "full_rsi_3rounds"):
                cand_skill.version_id = f"{arm}-skill-r2"
                cand_skill.fundamental_weight = 0.45
                cand_skill.momentum_weight = 0.35
                cand_skill.notice_weight = 0.20
                cand_skill.vol_cap_threshold = 0.026
                proposal_desc += "Skill R2: boost verified fundamental weight (0.45) & tighten vol cap (0.026)."
        else:
            if arm in ("memory_only", "full_rsi_3rounds"):
                weakest = min(attr.sector_accuracy.items(), key=lambda kv: kv[1])[0] if attr.sector_accuracy else ""
                if weakest:
                    cand_memory.sector_risk_scale[weakest] = 0.40
                    cand_memory.lessons.append(f"R3 strict cap on weakest evolution sector={weakest}")
                proposal_desc += f"Memory R3: further cap weakest sector ({weakest}) to 0.40x. "
            if arm in ("skill_only", "full_rsi_3rounds"):
                cand_skill.version_id = f"{arm}-skill-r3"
                cand_skill.momentum_lookback = 10
                cand_skill.min_signal_threshold = 0.011
                proposal_desc += "Skill R3: lengthen momentum lookback to 10d & raise entry threshold to 0.011."

        cand_val, _, _ = evaluate_arm_on_window(
            store,
            bounds,
            ResearchAgent(cand_skill, cand_memory, model_tag=f"{arm}:r{r}", rsi_round=r),
            "validation",
            run_id=f"{arm}-val-r{r}",
        )

        parent_obj = _validation_objective(active_val)
        cand_obj = _validation_objective(cand_val)
        accepted = (
            cand_val.leakage_violations == 0
            and cand_val.avg_process_score >= active_val.avg_process_score
            and cand_obj > parent_obj
        )
        status = "accepted" if accepted else "rolled_back"
        store.record_rsi_version(
            version_id=f"{arm}-r{r}",
            parent_version_id=f"{arm}-r{r-1}",
            rsi_round=r,
            proposal_summary=proposal_desc.strip(),
            config={"skill": asdict(cand_skill), "memory": asdict(cand_memory)},
            validation_metrics={
                "parent_obj": round(parent_obj, 5),
                "cand_obj": round(cand_obj, 5),
                "parent_sharpe": active_val.annualized_sharpe,
                "cand_sharpe": cand_val.annualized_sharpe,
                "parent_rank_ic": active_val.rank_ic_spearman,
                "cand_rank_ic": cand_val.rank_ic_spearman,
                "cand_dir_acc": cand_val.direction_accuracy,
            },
            status=status,  # type: ignore[arg-type]
        )

        history.append(
            {
                "round": r,
                "proposal": proposal_desc.strip(),
                "status": status,
                "parent_val_obj": round(parent_obj, 5),
                "candidate_val_obj": round(cand_obj, 5),
                "parent_val_sharpe": active_val.annualized_sharpe,
                "candidate_val_sharpe": cand_val.annualized_sharpe,
                "parent_val_rank_ic": active_val.rank_ic_spearman,
                "candidate_val_rank_ic": cand_val.rank_ic_spearman,
                "candidate_val_dir_acc": cand_val.direction_accuracy,
                "candidate_val_leakage": cand_val.leakage_violations,
            }
        )

        if accepted:
            active_skill = cand_skill
            active_memory = cand_memory
            active_val = cand_val

    assert last_attr is not None
    return active_skill, active_memory, history, last_attr


def run_full_ablation_benchmark(
    db_path: str | Path,
    report_dir: str | Path = "reports",
    bounds: WindowBounds = REAL_WINDOWS,
) -> Dict[str, object]:
    """Run all 5 ablation arms on real PIT DB, persist JSON & Markdown benchmark reports."""
    store = PITStore(db_path)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    base_skill = RSISkillConfig()
    base_memory = EpisodicMemory()

    arms: List[AblationArm] = [
        "no_update",
        "single_turn_reflection_only",
        "memory_only",
        "skill_only",
        "full_rsi_3rounds",
    ]

    results: Dict[str, object] = {
        "windows": bounds.model_dump(),
        "universe_size": len(store.list_tickers()),
        "arms": {},
    }

    for arm in arms:
        if arm in ("no_update", "single_turn_reflection_only"):
            skill, memory = RSISkillConfig(**asdict(base_skill)), EpisodicMemory()
            rsi_history: List[Dict[str, object]] = []
            evo_attr = None
            val_sum, _, val_curve = evaluate_arm_on_window(
                store,
                bounds,
                ResearchAgent(
                    skill,
                    memory,
                    model_tag=arm,
                    rsi_round=0,
                    single_turn_reflection=(arm == "single_turn_reflection_only"),
                ),
                "validation",
                run_id=f"{arm}-val",
            )
        else:
            skill, memory, rsi_history, evo_attr = run_controlled_rsi_rounds(
                store, bounds, arm, base_skill, base_memory
            )
            val_sum, _, val_curve = evaluate_arm_on_window(
                store,
                bounds,
                ResearchAgent(skill, memory, model_tag=f"{arm}:final", rsi_round=3),
                "validation",
                run_id=f"{arm}-val-final",
            )

        # Frozen Held-Out Evaluation (learning strictly disabled!)
        held_sum, held_decisions, held_curve = evaluate_arm_on_window(
            store,
            bounds,
            ResearchAgent(
                skill,
                memory,
                model_tag=f"{arm}:frozen",
                rsi_round=3 if arm not in ("no_update", "single_turn_reflection_only") else 0,
                single_turn_reflection=(arm == "single_turn_reflection_only"),
            ),
            "held_out",
            run_id=f"{arm}-heldout",
            allow_held_out=True,
        )
        held_attr = attribute_evolution_errors(store, held_decisions, horizon_bars=5)

        results["arms"][arm] = {  # type: ignore[index]
            "final_skill": asdict(skill),
            "final_memory": asdict(memory),
            "rsi_rounds": rsi_history,
            "validation": val_sum.model_dump(exclude={"decision_audits"}),
            "held_out": held_sum.model_dump(exclude={"decision_audits"}),
            "validation_curve": val_curve,
            "held_out_curve": held_curve,
            "held_out_sector_accuracy": held_attr.sector_accuracy,
            "held_out_top_failures": held_attr.top_failure_cases[:5],
            "evolution_attribution_summary": asdict(evo_attr) if evo_attr else None,
        }

    # Write JSON report
    json_path = report_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean Markdown report
    md_lines = [
        "# PIT-StockAgent 真实公开市场 5 组消融与 3 轮受控 RSI 评测报告",
        "",
        "> **免责声明**：本报告所有数据均来自公开合规市场接口，仅用于魔搭 AI 公开赛 2027 课题 4.2 科研与开源评测，不构成任何投资建议。",
        "",
        "## 1. 实验设置（严格防前视泄露）",
        f"- **标的池**：4 大行业（科技、新能源、消费、医药）共 `{results['universe_size']}` 只真实 A 股龙头",
        f"- **演化窗口（evolution）**：`{bounds.evolution_start}` ~ `{bounds.evolution_end}`",
        f"- **验证窗口（validation）**：`{bounds.validation_start}` ~ `{bounds.validation_end}`",
        f"- **留出测试窗口（held_out，冻结模型一次验收）**：`{bounds.held_out_start}` ~ `{bounds.held_out_end}`",
        "- **调仓周期与成本**：每 5 个交易日盘前 `09:00 CST (01:00 UTC)` 决策，以当日开盘价进场、第 5 个交易日收盘价结算，双边交易成本 `15 bps`。",
        "",
        "## 2. 留出测试窗口（Held-Out）5 组消融总表",
        "",
        "| 实验组 | 方向准确率 | IC (Pearson) | RankIC (Spearman) | 年化夏普 | 最大回撤 | 净收益率 | 过程审计分 | 泄露违规数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in arms:
        h = results["arms"][arm]["held_out"]  # type: ignore[index]
        md_lines.append(
            f"| `{arm}` | {h['direction_accuracy']:.2%} | {h['ic_pearson']} | {h['rank_ic_spearman']} | "
            f"{h['annualized_sharpe']:.2f} | {h['max_drawdown']:.2%} | {h['total_net_return']:+.2%} | "
            f"{h['avg_process_score']:.2f} | {h['leakage_violations']} |"
        )

    md_lines.extend(["", "## 3. 完整 3 轮 RSI（`full_rsi_3rounds`）验证准入与回滚记录", ""])
    md_lines.append("| 轮次 | 演化提案 | 验证决策 | 验证目标(父→子) | 验证夏普(父→子) | 验证RankIC(父→子) |")
    md_lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
    for row in results["arms"]["full_rsi_3rounds"]["rsi_rounds"]:  # type: ignore[index]
        md_lines.append(
            f"| R{row['round']} | {row['proposal']} | **{row['status']}** | "
            f"{row['parent_val_obj']} → {row['candidate_val_obj']} | "
            f"{row['parent_val_sharpe']} → {row['candidate_val_sharpe']} | "
            f"{row['parent_val_rank_ic']} → {row['candidate_val_rank_ic']} |"
        )

    md_lines.extend(["", "## 4. 留出窗口典型失败案例（客观记录退化与市场随机性）", ""])
    for fc in results["arms"]["full_rsi_3rounds"]["held_out_top_failures"]:  # type: ignore[index]
        md_lines.append(
            f"- `{fc['date']}` **{fc['ticker']} ({fc['sector']})**：预测 `{fc['predicted']}`（置信度 {fc['confidence']}），"
            f"实际 5 日收益 `{fc['realized_5d_return']:+.2%}`，组合影响 `{fc['weighted_impact']:+.4%}`"
        )

    (report_dir / "benchmark_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    store.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-round Controlled RSI & 5-way Ablation Benchmark.")
    parser.add_argument("--db", default="data/pit_market.db", help="Path to real PIT SQLite database")
    parser.add_argument("--report-dir", default="reports", help="Directory for JSON/Markdown reports")
    args = parser.parse_args()
    res = run_full_ablation_benchmark(args.db, args.report_dir)
    for arm, data in res["arms"].items():  # type: ignore[union-attr]
        h = data["held_out"]
        v = data["validation"]
        print(
            f"{arm:28s} | VAL Sharpe={v['annualized_sharpe']:+6.2f} RankIC={str(v['rank_ic_spearman']):>7s} | "
            f"HELD-OUT Sharpe={h['annualized_sharpe']:+6.2f} DirAcc={h['direction_accuracy']:.2%} "
            f"RankIC={str(h['rank_ic_spearman']):>7s} MaxDD={h['max_drawdown']:.2%} Leak={h['leakage_violations']}"
        )


if __name__ == "__main__":
    main()

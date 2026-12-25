"""Deterministic Objective Backtest & Process Verification Engine.

Zero LLM self-grading: computes exact Direction Accuracy, IC/RankIC,
net portfolio Sharpe & Max Drawdown (after transaction costs), and
verifies every cited evidence ID & financial metric against SQLite ground truth.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

from pit_stock_agent.pit_sandbox import PITStore, to_canonical_utc
from pit_stock_agent.schemas import (
    AgentDecision,
    EvaluationSummary,
    ProcessAuditResult,
    WindowMode,
)


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def _rank_average(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda kv: kv[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) < 2:
        return None
    return _pearson(_rank_average(xs), _rank_average(ys))


def _decision_signal(d: AgentDecision) -> float:
    if d.direction == "up":
        return d.confidence
    if d.direction == "down":
        return -d.confidence
    return 0.0


class DeterministicEvaluator:
    """Audits decision provenance and evaluates quantitative performance."""

    def __init__(
        self,
        store: PITStore,
        horizon_bars: int = 1,
        cost_bps: float = 15.0,
        flat_band: float = 0.002,
        metric_rel_tol: float = 0.01,
    ) -> None:
        self.store = store
        self.horizon_bars = horizon_bars
        self.cost_bps = cost_bps
        self.flat_band = flat_band
        self.metric_rel_tol = metric_rel_tol

    def audit_decision(self, run_id: str, decision: AgentDecision) -> ProcessAuditResult:
        as_of_canon = to_canonical_utc(decision.as_of_time)
        retrieved_ids = self.store.get_retrieved_evidence_ids(run_id, as_of_canon)
        violations: List[str] = []
        hard_leakage = False

        if not decision.cited_evidence_ids:
            violations.append("missing_cited_evidence")

        for eid in decision.cited_evidence_ids:
            meta = self.store.get_evidence_meta(eid)
            if meta is None:
                violations.append(f"fabricated_evidence_id:{eid}")
                hard_leakage = True
                continue
            _, avail_at, _, _ = meta
            if avail_at > as_of_canon:
                violations.append(f"lookahead_evidence_cited:{eid}")
                hard_leakage = True
                continue
            if eid not in retrieved_ids:
                violations.append(f"unretrieved_evidence_cited:{eid}")

        metrics_valid = True
        for cm in decision.cited_metrics:
            meta = self.store.get_evidence_meta(cm.evidence_id)
            if meta is None:
                violations.append(f"fabricated_metric_evidence:{cm.evidence_id}")
                metrics_valid = False
                hard_leakage = True
                continue
            _, avail_at, true_metric_name, true_value = meta
            if avail_at > as_of_canon:
                violations.append(f"lookahead_metric_cited:{cm.evidence_id}")
                metrics_valid = False
                hard_leakage = True
                continue
            if true_metric_name != cm.metric_name or true_value is None:
                violations.append(f"metric_name_mismatch:{cm.evidence_id}:{cm.metric_name}")
                metrics_valid = False
                continue
            tol = max(1e-6, self.metric_rel_tol * abs(true_value))
            if abs(cm.claimed_value - true_value) > tol:
                violations.append(
                    f"metric_value_mismatch:{cm.evidence_id}:{cm.claimed_value}!={true_value}"
                )
                metrics_valid = False

        evidence_valid = not any(
            v.startswith(("missing_cited", "fabricated_evidence", "lookahead_evidence", "unretrieved_evidence"))
            for v in violations
        )

        if hard_leakage:
            score = 0.0
        else:
            score = 0.0
            if evidence_valid:
                score += 0.5
            if metrics_valid:
                score += 0.3
            if len(decision.reasoning_chain.strip()) >= 20:
                score += 0.2

        return ProcessAuditResult(
            ticker=decision.ticker,
            decision_date=decision.decision_date,
            evidence_valid=evidence_valid,
            metrics_valid=metrics_valid,
            process_score=round(score, 4),
            violations=violations,
        )

    def evaluate(
        self,
        run_id: str,
        decisions: List[AgentDecision],
        window_mode: WindowMode,
        model_version: str,
        rsi_round: int = 0,
    ) -> EvaluationSummary:
        if not decisions:
            raise ValueError("Cannot evaluate empty decision list.")

        audits: List[ProcessAuditResult] = []
        signals: List[float] = []
        realized_returns: List[float] = []
        hits = 0
        valid_return_count = 0
        leakage_violations = 0

        by_date: Dict[str, List[tuple[AgentDecision, float]]] = defaultdict(list)

        for d in decisions:
            audit = self.audit_decision(run_id, d)
            audits.append(audit)
            if any("lookahead" in v or "fabricated" in v for v in audit.violations):
                leakage_violations += 1

            fwd_ret = self.store.get_forward_return(d.ticker, d.decision_date, self.horizon_bars)
            if fwd_ret is None:
                continue

            valid_return_count += 1
            signals.append(_decision_signal(d))
            realized_returns.append(fwd_ret)
            by_date[d.decision_date].append((d, fwd_ret))

            if d.direction == "up" and fwd_ret > 0:
                hits += 1
            elif d.direction == "down" and fwd_ret < 0:
                hits += 1
            elif d.direction == "flat" and abs(fwd_ret) <= self.flat_band:
                hits += 1

        direction_acc = (hits / valid_return_count) if valid_return_count else 0.0
        ic = _pearson(signals, realized_returns)
        rank_ic = _spearman(signals, realized_returns)

        # Portfolio simulation grouped by decision_date with turnover cost
        period_returns: List[float] = []
        prev_weights: Dict[str, float] = {}
        cost_rate = self.cost_bps / 10000.0

        for dt in sorted(by_date.keys()):
            day_items = by_date[dt]
            gross_exposure = sum(abs(d.target_weight) for d, _ in day_items)
            scale = (1.0 / gross_exposure) if gross_exposure > 1.0 else 1.0

            cur_weights: Dict[str, float] = {}
            gross_ret = 0.0
            for d, fwd_ret in day_items:
                w = d.target_weight * scale
                cur_weights[d.ticker] = w
                gross_ret += w * fwd_ret

            all_tickers = set(prev_weights.keys()) | set(cur_weights.keys())
            turnover = sum(abs(cur_weights.get(t, 0.0) - prev_weights.get(t, 0.0)) for t in all_tickers)
            net_ret = gross_ret - turnover * cost_rate
            period_returns.append(net_ret)
            prev_weights = cur_weights

        equity = 1.0
        peak = 1.0
        max_dd = 0.0
        for r in period_returns:
            equity *= 1.0 + r
            if equity > peak:
                peak = equity
            dd = (peak - equity) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        total_net_return = equity - 1.0
        if len(period_returns) >= 2:
            mean_r = sum(period_returns) / len(period_returns)
            var_r = sum((r - mean_r) ** 2 for r in period_returns) / (len(period_returns) - 1)
            std_r = math.sqrt(var_r)
            ann_factor = math.sqrt(252.0 / self.horizon_bars)
            sharpe = (mean_r / std_r * ann_factor) if std_r > 1e-12 else 0.0
        else:
            sharpe = 0.0

        avg_proc = sum(a.process_score for a in audits) / len(audits)
        ev_pass = sum(1 for a in audits if a.evidence_valid and a.metrics_valid) / len(audits)
        total_tokens = sum(d.prompt_tokens + d.completion_tokens for d in decisions)
        avg_lat = sum(d.latency_ms for d in decisions) / len(decisions)

        return EvaluationSummary(
            run_id=run_id,
            model_version=model_version,
            rsi_round=rsi_round,
            window_mode=window_mode,
            num_decisions=len(decisions),
            direction_accuracy=round(direction_acc, 4),
            ic_pearson=round(ic, 4) if ic is not None else None,
            rank_ic_spearman=round(rank_ic, 4) if rank_ic is not None else None,
            annualized_sharpe=round(sharpe, 4),
            max_drawdown=round(max_dd, 4),
            total_net_return=round(total_net_return, 4),
            avg_process_score=round(avg_proc, 4),
            evidence_pass_rate=round(ev_pass, 4),
            leakage_violations=leakage_violations,
            total_tokens=total_tokens,
            avg_latency_ms=round(avg_lat, 2),
            decision_audits=audits,
        )

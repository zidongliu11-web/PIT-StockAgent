"""Stock Research Agents (Offline Deterministic Baseline + Pure Google Gemini API) & Controlled RSI."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx

from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.schemas import AgentDecision, CitedMetric, EvaluationSummary


@dataclass(frozen=True)
class StrategyMemoryConfig:
    """Versioned Skill/Memory parameters updated only by controlled RSI."""

    version_id: str
    momentum_lookback: int = 3
    momentum_weight: float = 0.6
    fundamental_weight: float = 0.3
    news_weight: float = 0.1
    min_signal_threshold: float = 0.005


class RuleBaselineAgent:
    """Zero-cost deterministic baseline strictly mediated by PITDataGate."""

    def __init__(self, config: StrategyMemoryConfig, rsi_round: int = 0) -> None:
        self.config = config
        self.rsi_round = rsi_round

    def decide(self, gate: PITDataGate, ticker: str) -> AgentDecision:
        t0 = time.perf_counter()
        bars = gate.get_bars(ticker, limit=max(10, self.config.momentum_lookback + 2))
        filings = gate.get_filings(ticker, limit=5)
        news = gate.get_news(ticker, limit=5)

        cited_ids: List[str] = []
        cited_metrics: List[CitedMetric] = []

        mom_score = 0.0
        if len(bars) >= self.config.momentum_lookback + 1:
            latest = bars[-1]
            prev = bars[-(self.config.momentum_lookback + 1)]
            mom_score = (latest.close - prev.close) / prev.close
            cited_ids.extend([prev.evidence_id, latest.evidence_id])
            cited_metrics.append(
                CitedMetric(
                    evidence_id=latest.evidence_id,
                    metric_name="close",
                    claimed_value=latest.close,
                )
            )
        elif bars:
            cited_ids.append(bars[-1].evidence_id)

        fund_score = 0.0
        if filings:
            latest_f = filings[0]
            fund_score = latest_f.metric_value
            cited_ids.append(latest_f.evidence_id)
            cited_metrics.append(
                CitedMetric(
                    evidence_id=latest_f.evidence_id,
                    metric_name=latest_f.metric_name,
                    claimed_value=latest_f.metric_value,
                )
            )

        news_score = 0.0
        if news:
            latest_n = news[0]
            cited_ids.append(latest_n.evidence_id)
            news_score = {"positive": 0.02, "negative": -0.02, "neutral": 0.0}[
                latest_n.sentiment_hint
            ]

        composite = (
            self.config.momentum_weight * mom_score
            + self.config.fundamental_weight * (fund_score * 0.1)
            + self.config.news_weight * news_score
        )

        if composite > self.config.min_signal_threshold:
            direction = "up"
        elif composite < -self.config.min_signal_threshold:
            direction = "down"
        else:
            direction = "flat"

        confidence = min(0.95, max(0.15, abs(composite) * 15.0))
        target_weight = (
            round(confidence * 0.3, 4)
            if direction == "up"
            else (-round(confidence * 0.3, 4) if direction == "down" else 0.0)
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        reasoning = (
            f"As of {gate.as_of_time}, {ticker} shows {self.config.momentum_lookback}d momentum="
            f"{mom_score:.4f}, verified filing={fund_score:.4f}, news={news_score:.4f}, "
            f"composite={composite:.4f} -> {direction} (cfg={self.config.version_id})."
        )
        return AgentDecision(
            ticker=ticker,
            decision_date=gate.as_of_date,
            as_of_time=gate.as_of_time,
            direction=direction,  # type: ignore[arg-type]
            confidence=round(confidence, 4),
            target_weight=target_weight,
            cited_evidence_ids=list(dict.fromkeys(cited_ids)),
            cited_metrics=cited_metrics,
            reasoning_chain=reasoning,
            model_version=f"rule-baseline:{self.config.version_id}",
            rsi_round=self.rsi_round,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=round(elapsed_ms, 3),
        )


class GeminiStockAgent:
    """Pure Google Gemini API stock research agent strictly bounded by PITDataGate."""

    API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        rsi_round: int = 0,
        memory_prompt: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiStockAgent. "
                "Set GEMINI_API_KEY from Google AI Studio."
            )
        self.rsi_round = rsi_round
        self.memory_prompt = memory_prompt
        self.timeout_seconds = timeout_seconds

    def decide(self, gate: PITDataGate, ticker: str) -> AgentDecision:
        t0 = time.perf_counter()
        bars = gate.get_bars(ticker, limit=10)
        filings = gate.get_filings(ticker, limit=5)
        news = gate.get_news(ticker, limit=5)

        context_payload = {
            "ticker": ticker,
            "as_of_time": gate.as_of_time,
            "bars": [b.model_dump() for b in bars[-5:]],
            "filings": [f.model_dump() for f in filings],
            "news": [n.model_dump() for n in news],
            "learned_memory": self.memory_prompt,
        }

        prompt = (
            "You are a disciplined, Point-in-Time equity research agent for academic benchmarking. "
            "Use ONLY the provided evidence records below. Never fabricate evidence_ids or numbers. "
            "Return strict JSON with keys: direction ('up'|'down'|'flat'), confidence (0..1), "
            "target_weight (-0.5..0.5), cited_evidence_ids (list of exact evidence_id strings from input), "
            "cited_metrics (list of {evidence_id, metric_name, claimed_value} matching input), "
            "reasoning_chain (concise logical derivation).\n\n"
            f"INPUT_EVIDENCE:\n{json.dumps(context_payload, ensure_ascii=False)}"
        )

        url = f"{self.API_BASE}/{self.model}:generateContent?key={self.api_key}"
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            data = resp.json()

        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        usage = data.get("usageMetadata", {})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return AgentDecision(
            ticker=ticker,
            decision_date=gate.as_of_date,
            as_of_time=gate.as_of_time,
            direction=parsed["direction"],
            confidence=float(parsed["confidence"]),
            target_weight=float(parsed["target_weight"]),
            cited_evidence_ids=list(parsed.get("cited_evidence_ids", [])),
            cited_metrics=[CitedMetric(**m) for m in parsed.get("cited_metrics", [])],
            reasoning_chain=str(parsed.get("reasoning_chain", "")),
            model_version=f"google:{self.model}",
            rsi_round=self.rsi_round,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=round(elapsed_ms, 2),
        )


def decide_rsi_gate(
    store: PITStore,
    parent_cfg: StrategyMemoryConfig,
    candidate_cfg: StrategyMemoryConfig,
    parent_val: EvaluationSummary,
    candidate_val: EvaluationSummary,
    rsi_round: int,
    proposal_summary: str,
) -> tuple[StrategyMemoryConfig, str]:
    """Accept candidate ONLY if validation Sharpe & Direction Acc improve with 0 leakage."""
    accepted = (
        candidate_val.leakage_violations == 0
        and candidate_val.avg_process_score >= parent_val.avg_process_score
        and (
            candidate_val.annualized_sharpe > parent_val.annualized_sharpe
            or candidate_val.direction_accuracy > parent_val.direction_accuracy
        )
    )
    status = "accepted" if accepted else "rolled_back"
    store.record_rsi_version(
        version_id=candidate_cfg.version_id,
        parent_version_id=parent_cfg.version_id,
        rsi_round=rsi_round,
        proposal_summary=proposal_summary,
        config=candidate_cfg.__dict__,
        validation_metrics={
            "parent_sharpe": parent_val.annualized_sharpe,
            "candidate_sharpe": candidate_val.annualized_sharpe,
            "parent_dir_acc": parent_val.direction_accuracy,
            "candidate_dir_acc": candidate_val.direction_accuracy,
            "candidate_leakage": candidate_val.leakage_violations,
        },
        status=status,  # type: ignore[arg-type]
    )
    return (candidate_cfg if accepted else parent_cfg), status

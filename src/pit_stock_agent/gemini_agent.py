"""Stock Research Agents (Offline Deterministic Baseline + Pure Google Gemini API) & Controlled RSI.

Strictly 100% Google AI ecosystem (`generativelanguage.googleapis.com` Gemini API only).
Supports three pure-Google benchmark configurations:
  1. `gemini-2.5-flash-base`              (single-pass PIT-bounded decision)
  2. `gemini-2.5-flash-single-reflection` (two-step intra-turn critique, no cross-period persistence)
  3. `gemini-2.5-flash-rsi-memory`        (single-pass enriched with persistent evolution RSI memory)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import httpx

from pit_stock_agent.pit_sandbox import PITDataGate, PITStore
from pit_stock_agent.schemas import AgentDecision, CitedMetric, EvaluationSummary


# Published Google AI Studio standard-tier reference pricing (USD per 1M tokens)
GEMINI_PRICING_USD_PER_1M: Dict[str, Dict[str, float]] = {
    "gemini-2.5-flash": {"input": 0.15, "output": 0.60},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    "gemini-2.5-pro": {"input": 1.25, "output": 10.00},
}


def estimate_gemini_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate Google Gemini API USD cost from exact token counts."""
    rates = GEMINI_PRICING_USD_PER_1M.get(model, GEMINI_PRICING_USD_PER_1M["gemini-2.5-flash"])
    cost = (prompt_tokens / 1_000_000.0) * rates["input"] + (
        completion_tokens / 1_000_000.0
    ) * rates["output"]
    return round(cost, 8)


def _approx_token_count(text: str) -> int:
    """Deterministic token estimator for dry-run mock responses (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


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


def build_dry_run_gemini_response(
    prompt: str,
    context_payload: Dict[str, Any],
    *,
    stage: str = "initial",
    draft_decision: Optional[Dict[str, Any]] = None,
    rsi_memory_struct: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deterministic mock Google Gemini `generateContent` response strictly using PIT context.

    Never reads SQLite directly and never leaks future evidence; computes a grounded
    decision strictly from `context_payload` records returned by `PITDataGate`.
    """
    bars = context_payload.get("bars") or []
    filings = context_payload.get("filings") or []
    news = context_payload.get("news") or []
    ticker = str(context_payload.get("ticker", "UNKNOWN"))
    as_of_time = str(context_payload.get("as_of_time", ""))
    sector = str(bars[-1].get("sector", "未知")) if bars else "未知"

    cited_ids: List[str] = []
    cited_metrics: List[Dict[str, Any]] = []

    mom_ret = 0.0
    daily_vol = 0.02
    if len(bars) >= 2:
        first_bar = bars[0]
        last_bar = bars[-1]
        if float(first_bar["close"]) > 0:
            mom_ret = (float(last_bar["close"]) - float(first_bar["close"])) / float(first_bar["close"])
        cited_ids.extend([str(first_bar["evidence_id"]), str(last_bar["evidence_id"])])
        cited_metrics.append(
            {
                "evidence_id": str(last_bar["evidence_id"]),
                "metric_name": "close",
                "claimed_value": float(last_bar["close"]),
            }
        )
        rets = [
            (float(bars[i]["close"]) - float(bars[i - 1]["close"])) / float(bars[i - 1]["close"])
            for i in range(1, len(bars))
            if float(bars[i - 1]["close"]) > 0
        ]
        if len(rets) >= 2:
            mu = sum(rets) / len(rets)
            daily_vol = math.sqrt(sum((r - mu) ** 2 for r in rets) / (len(rets) - 1))
    elif bars:
        cited_ids.append(str(bars[-1]["evidence_id"]))
        cited_metrics.append(
            {
                "evidence_id": str(bars[-1]["evidence_id"]),
                "metric_name": "close",
                "claimed_value": float(bars[-1]["close"]),
            }
        )

    fund_vals: Dict[str, float] = {}
    for f in filings:
        m_name = str(f["metric_name"])
        if m_name in fund_vals:
            continue
        val = float(f["metric_value"])
        fund_vals[m_name] = val
        cited_ids.append(str(f["evidence_id"]))
        cited_metrics.append(
            {
                "evidence_id": str(f["evidence_id"]),
                "metric_name": m_name,
                "claimed_value": val,
            }
        )

    rev_yoy = max(-0.8, min(1.0, fund_vals.get("revenue_yoy", 0.0)))
    np_yoy = max(-0.8, min(1.0, fund_vals.get("net_profit_yoy", 0.0)))
    roe = max(-0.3, min(0.5, fund_vals.get("roe", 0.0)))
    fund_score = 0.45 * rev_yoy + 0.35 * np_yoy + 0.20 * roe

    news_score = 0.0
    for n in news[:3]:
        cited_ids.append(str(n["evidence_id"]))
        news_score += {"positive": 0.015, "negative": -0.02, "neutral": 0.0}.get(
            str(n.get("sentiment_hint", "neutral")), 0.0
        )

    # Apply structured RSI episodic memory ONLY if explicitly supplied (gemini-2.5-flash-rsi-memory)
    mom_weight = 0.45
    fund_weight = 0.35
    news_weight = 0.20
    risk_scale = 1.0
    mem_note = ""
    if rsi_memory_struct:
        sec_risk = (rsi_memory_struct.get("sector_risk_scale") or {}).get(sector, 1.0)
        reg_risk_map = rsi_memory_struct.get("regime_risk_scale") or {}
        reg_mom_map = rsi_memory_struct.get("regime_momentum_scale") or {}
        vol_th = float(rsi_memory_struct.get("vol_regime_threshold") or 0.022)
        local_regime = "high_vol_chop" if daily_vol >= vol_th else "low_vol_trend"
        risk_scale = float(sec_risk) * float(reg_risk_map.get(local_regime, 1.0))
        mom_weight = 0.35 * float(reg_mom_map.get(local_regime, 1.0))
        fund_weight = 0.45
        news_weight = 0.20
        mem_note = (
            f" Applied evolution RSI memory (regime={local_regime}, "
            f"risk_scale={risk_scale:.2f}, fund_w={fund_weight:.2f})."
        )

    composite = mom_weight * mom_ret + fund_weight * (fund_score * 0.12) + news_weight * news_score

    reflection_note = ""
    if stage == "reflection" and draft_decision is not None:
        # Intra-turn self-critique: damp signals conflicting with fundamentals or elevated vol
        if composite > 0 and fund_score < -0.10:
            composite *= 0.55
            reflection_note = " Single-turn critique damped bullish call against negative earnings."
        elif composite < 0 and fund_score > 0.20:
            composite *= 0.55
            reflection_note = " Single-turn critique damped bearish call against strong earnings."
        if daily_vol > 0.030:
            composite *= 0.70
            reflection_note += " Single-turn critique tightened exposure under elevated daily volatility."

    threshold = 0.008
    if composite > threshold:
        direction = "up"
    elif composite < -threshold:
        direction = "down"
    else:
        direction = "flat"

    confidence = round(min(0.95, max(0.12, abs(composite) * 14.0)), 4)
    vol_damp = 0.65 if daily_vol > 0.028 else 1.0
    eff_w = min(0.15, confidence * 0.15 * vol_damp * risk_scale)
    target_weight = round(eff_w, 4) if direction == "up" else (-round(eff_w, 4) if direction == "down" else 0.0)

    decision_obj = {
        "direction": direction,
        "confidence": confidence,
        "target_weight": target_weight,
        "cited_evidence_ids": list(dict.fromkeys(cited_ids)),
        "cited_metrics": cited_metrics,
        "reasoning_chain": (
            f"[PIT {as_of_time}] {ticker} ({sector}): mom={mom_ret:+.4f}, "
            f"fund={fund_score:+.4f}, news={news_score:+.4f}, vol={daily_vol:.4f} -> "
            f"{direction} (score={composite:+.4f}).{mem_note}{reflection_note}"
        ),
    }

    text = json.dumps(decision_obj, ensure_ascii=False, sort_keys=True)
    prompt_tokens = _approx_token_count(prompt)
    completion_tokens = _approx_token_count(text)
    return {
        "candidates": [{"content": {"parts": [{"text": text}]}}],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "candidatesTokenCount": completion_tokens,
            "totalTokenCount": prompt_tokens + completion_tokens,
        },
    }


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
        *,
        config_name: Optional[str] = None,
        enable_single_reflection: bool = False,
        dry_run: bool = False,
        rsi_memory_struct: Optional[Dict[str, Any]] = None,
        transport: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.dry_run = dry_run
        self.transport = transport
        if not self.dry_run and self.transport is None and not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is required for GeminiStockAgent when dry_run=False. "
                "Set GEMINI_API_KEY from Google AI Studio or pass dry_run=True for deterministic CI."
            )
        self.rsi_round = rsi_round
        self.memory_prompt = memory_prompt
        self.rsi_memory_struct = rsi_memory_struct
        self.enable_single_reflection = enable_single_reflection
        self.config_name = config_name or f"google:{self.model}"
        self.timeout_seconds = timeout_seconds

    def _invoke_gemini(
        self,
        prompt: str,
        context_payload: Dict[str, Any],
        *,
        stage: str = "initial",
        draft_decision: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        url = f"{self.API_BASE}/{self.model}:generateContent?key={self.api_key or 'DRY_RUN'}"
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        if self.transport is not None:
            return self.transport(url, body)
        if self.dry_run:
            return build_dry_run_gemini_response(
                prompt,
                context_payload,
                stage=stage,
                draft_decision=draft_decision,
                rsi_memory_struct=self.rsi_memory_struct,
            )

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(url, json=body)
            resp.raise_for_status()
            return resp.json()

    def decide(self, gate: PITDataGate, ticker: str) -> AgentDecision:
        t0 = time.perf_counter()
        bars = gate.get_bars(ticker, limit=10)
        filings = gate.get_filings(ticker, limit=6)
        news = gate.get_news(ticker, limit=5)

        context_payload: Dict[str, Any] = {
            "ticker": ticker,
            "as_of_time": gate.as_of_time,
            "bars": [b.model_dump() for b in bars[-6:]],
            "filings": [f.model_dump() for f in filings],
            "news": [n.model_dump() for n in news],
            "learned_memory": self.memory_prompt,
        }

        base_prompt = (
            "You are a disciplined, Point-in-Time equity research agent for academic benchmarking. "
            "Use ONLY the provided evidence records below. Never fabricate evidence_ids or numbers. "
            "Return strict JSON with keys: direction ('up'|'down'|'flat'), confidence (0..1), "
            "target_weight (-0.5..0.5), cited_evidence_ids (list of exact evidence_id strings from input), "
            "cited_metrics (list of {evidence_id, metric_name, claimed_value} matching input), "
            "reasoning_chain (concise logical derivation).\n\n"
            f"INPUT_EVIDENCE:\n{json.dumps(context_payload, ensure_ascii=False, sort_keys=True)}"
        )

        data = self._invoke_gemini(base_prompt, context_payload, stage="initial")
        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(raw_text)
        usage = data.get("usageMetadata", {})
        prompt_tokens = int(usage.get("promptTokenCount", 0))
        completion_tokens = int(usage.get("candidatesTokenCount", 0))

        # Optional single-turn intra-step reflection (NEVER persists across periods)
        if self.enable_single_reflection:
            reflection_prompt = (
                "Perform a strict intra-step self-critique of your draft equity research decision below. "
                "Verify every cited_evidence_id and cited_metrics value against INPUT_EVIDENCE, check for "
                "earnings-vs-momentum conflicts and volatility risk, and output a revised strict JSON "
                "with the exact same schema. Do not persist state across dates.\n\n"
                f"DRAFT_DECISION:\n{json.dumps(parsed, ensure_ascii=False, sort_keys=True)}\n\n"
                f"INPUT_EVIDENCE:\n{json.dumps(context_payload, ensure_ascii=False, sort_keys=True)}"
            )
            ref_data = self._invoke_gemini(
                reflection_prompt,
                context_payload,
                stage="reflection",
                draft_decision=parsed,
            )
            ref_text = ref_data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(ref_text)
            ref_usage = ref_data.get("usageMetadata", {})
            prompt_tokens += int(ref_usage.get("promptTokenCount", 0))
            completion_tokens += int(ref_usage.get("candidatesTokenCount", 0))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        target_w = max(-1.0, min(1.0, float(parsed["target_weight"])))
        conf = max(0.0, min(1.0, float(parsed["confidence"])))

        return AgentDecision(
            ticker=ticker,
            decision_date=gate.as_of_date,
            as_of_time=gate.as_of_time,
            direction=parsed["direction"],
            confidence=conf,
            target_weight=target_w,
            cited_evidence_ids=list(parsed.get("cited_evidence_ids", [])),
            cited_metrics=[CitedMetric(**m) for m in parsed.get("cited_metrics", [])],
            reasoning_chain=str(parsed.get("reasoning_chain", "")),
            model_version=self.config_name,
            rsi_round=self.rsi_round,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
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

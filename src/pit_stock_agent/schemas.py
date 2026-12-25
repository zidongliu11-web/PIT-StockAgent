"""Core data contracts for PIT-StockAgent (Topic 4.2)."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


Direction = Literal["up", "down", "flat"]
WindowMode = Literal["evolution", "validation", "held_out"]
RSIVersionStatus = Literal["candidate", "accepted", "rejected", "rolled_back"]


class BarRecord(BaseModel):
    evidence_id: str
    ticker: str
    sector: str
    trade_date: str  # YYYY-MM-DD
    open: float
    high: float
    low: float
    close: float
    volume: float
    available_at: str  # ISO-8601 UTC timestamp, e.g. 2025-10-20T16:00:00Z


class FilingRecord(BaseModel):
    evidence_id: str
    ticker: str
    report_period: str  # e.g. 2025-Q3
    metric_name: str  # e.g. revenue_yoy, net_margin, roe
    metric_value: float
    unit: str
    available_at: str  # Exact disclosure timestamp (strictly after report_period)
    source_ref: str


class NewsRecord(BaseModel):
    evidence_id: str
    ticker: str
    headline: str
    summary: str
    sentiment_hint: Literal["positive", "negative", "neutral"]
    available_at: str  # Exact publication timestamp
    source_ref: str


class CitedMetric(BaseModel):
    evidence_id: str
    metric_name: str
    claimed_value: float


class AgentDecision(BaseModel):
    ticker: str
    decision_date: str  # YYYY-MM-DD
    as_of_time: str  # ISO-8601 UTC
    direction: Direction
    confidence: float = Field(ge=0.0, le=1.0)
    target_weight: float = Field(ge=-1.0, le=1.0)
    cited_evidence_ids: List[str] = Field(default_factory=list)
    cited_metrics: List[CitedMetric] = Field(default_factory=list)
    reasoning_chain: str
    model_version: str
    rsi_round: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


class AuditTrace(BaseModel):
    trace_id: str
    run_id: str
    ticker: Optional[str]
    tool_name: str
    as_of_time: str
    query_params: Dict[str, object]
    returned_evidence_ids: List[str]
    status: Literal["ok", "blocked_lookahead", "blocked_budget", "blocked_window"]
    detail: str = ""
    created_at: str


class WindowBounds(BaseModel):
    evolution_start: str  # YYYY-MM-DD
    evolution_end: str
    validation_start: str
    validation_end: str
    held_out_start: str
    held_out_end: str

    def validate_disjoint(self) -> None:
        if not (
            self.evolution_start
            <= self.evolution_end
            < self.validation_start
            <= self.validation_end
            < self.held_out_start
            <= self.held_out_end
        ):
            raise ValueError(
                "Time windows must be strictly ordered and disjoint: "
                "evolution < validation < held_out."
            )

    def classify_date(self, date_str: str) -> Optional[WindowMode]:
        if self.evolution_start <= date_str <= self.evolution_end:
            return "evolution"
        if self.validation_start <= date_str <= self.validation_end:
            return "validation"
        if self.held_out_start <= date_str <= self.held_out_end:
            return "held_out"
        return None


class ProcessAuditResult(BaseModel):
    ticker: str
    decision_date: str
    evidence_valid: bool
    metrics_valid: bool
    process_score: float = Field(ge=0.0, le=1.0)
    violations: List[str] = Field(default_factory=list)


class EvaluationSummary(BaseModel):
    run_id: str
    model_version: str
    rsi_round: int
    window_mode: WindowMode
    num_decisions: int
    direction_accuracy: float
    ic_pearson: Optional[float]
    rank_ic_spearman: Optional[float]
    annualized_sharpe: float
    max_drawdown: float
    total_net_return: float
    avg_process_score: float
    evidence_pass_rate: float
    leakage_violations: int
    total_tokens: int
    avg_latency_ms: float
    decision_audits: List[ProcessAuditResult] = Field(default_factory=list)

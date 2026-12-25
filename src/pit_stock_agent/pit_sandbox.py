"""Point-in-Time (PIT) SQLite Sandbox & Access Gate.

Enforces strict temporal isolation at the database query layer so that
no agent can observe future bars, unannounced financial filings, or
post-decision news. Every tool invocation and violation is persisted
in an immutable audit log.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from pit_stock_agent.schemas import (
    AuditTrace,
    BarRecord,
    FilingRecord,
    NewsRecord,
    RSIVersionStatus,
    WindowBounds,
    WindowMode,
)


class PITError(RuntimeError):
    """Base error for Point-in-Time sandbox violations."""


class LookAheadViolationError(PITError):
    """Raised when a caller requests data strictly after as_of_time."""


class HeldOutAccessError(PITError):
    """Raised when held_out data is accessed while evolution/tuning is active."""


class BudgetExceededError(PITError):
    """Raised when an agent exceeds its per-decision tool call budget."""


def parse_utc_iso(ts: str) -> datetime:
    """Validate and parse an ISO-8601 UTC timestamp (must end with Z or +00:00)."""
    norm = ts.strip()
    if norm.endswith("Z"):
        norm = norm[:-1] + "+00:00"
    dt = datetime.fromisoformat(norm)
    if dt.tzinfo is None:
        raise ValueError(f"Timestamp must include UTC timezone: {ts!r}")
    return dt.astimezone(timezone.utc)


def to_canonical_utc(ts: str) -> str:
    """Normalize any valid UTC ISO timestamp to YYYY-MM-DDTHH:MM:SSZ."""
    dt = parse_utc_iso(ts)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class PITStore:
    """SQLite storage backing bars, filings, news, audit traces, and RSI versions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.conn.close()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS bars (
                evidence_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                sector TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                open REAL NOT NULL,
                high REAL NOT NULL,
                low REAL NOT NULL,
                close REAL NOT NULL,
                volume REAL NOT NULL,
                available_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_bars_ticker_avail
                ON bars (ticker, available_at);
            CREATE INDEX IF NOT EXISTS idx_bars_ticker_date
                ON bars (ticker, trade_date);

            CREATE TABLE IF NOT EXISTS filings (
                evidence_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                report_period TEXT NOT NULL,
                metric_name TEXT NOT NULL,
                metric_value REAL NOT NULL,
                unit TEXT NOT NULL,
                available_at TEXT NOT NULL,
                source_ref TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_filings_ticker_avail
                ON filings (ticker, available_at);

            CREATE TABLE IF NOT EXISTS news (
                evidence_id TEXT PRIMARY KEY,
                ticker TEXT NOT NULL,
                headline TEXT NOT NULL,
                summary TEXT NOT NULL,
                sentiment_hint TEXT NOT NULL,
                available_at TEXT NOT NULL,
                source_ref TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_news_ticker_avail
                ON news (ticker, available_at);

            CREATE TABLE IF NOT EXISTS audit_log (
                trace_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                ticker TEXT,
                tool_name TEXT NOT NULL,
                as_of_time TEXT NOT NULL,
                query_params_json TEXT NOT NULL,
                returned_evidence_ids_json TEXT NOT NULL,
                status TEXT NOT NULL,
                detail TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_audit_run_asof
                ON audit_log (run_id, as_of_time);

            CREATE TABLE IF NOT EXISTS rsi_versions (
                version_id TEXT PRIMARY KEY,
                parent_version_id TEXT,
                rsi_round INTEGER NOT NULL,
                proposal_summary TEXT NOT NULL,
                config_json TEXT NOT NULL,
                validation_metrics_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def insert_bars(self, records: List[BarRecord]) -> None:
        rows = [
            (
                r.evidence_id,
                r.ticker,
                r.sector,
                r.trade_date,
                r.open,
                r.high,
                r.low,
                r.close,
                r.volume,
                to_canonical_utc(r.available_at),
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO bars
            (evidence_id, ticker, sector, trade_date, open, high, low, close, volume, available_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def insert_filings(self, records: List[FilingRecord]) -> None:
        rows = [
            (
                r.evidence_id,
                r.ticker,
                r.report_period,
                r.metric_name,
                r.metric_value,
                r.unit,
                to_canonical_utc(r.available_at),
                r.source_ref,
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO filings
            (evidence_id, ticker, report_period, metric_name, metric_value, unit, available_at, source_ref)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def insert_news(self, records: List[NewsRecord]) -> None:
        rows = [
            (
                r.evidence_id,
                r.ticker,
                r.headline,
                r.summary,
                r.sentiment_hint,
                to_canonical_utc(r.available_at),
                r.source_ref,
            )
            for r in records
        ]
        self.conn.executemany(
            """
            INSERT OR REPLACE INTO news
            (evidence_id, ticker, headline, summary, sentiment_hint, available_at, source_ref)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self.conn.commit()

    def record_audit(self, trace: AuditTrace) -> None:
        self.conn.execute(
            """
            INSERT INTO audit_log
            (trace_id, run_id, ticker, tool_name, as_of_time, query_params_json,
             returned_evidence_ids_json, status, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace.trace_id,
                trace.run_id,
                trace.ticker,
                trace.tool_name,
                to_canonical_utc(trace.as_of_time),
                json.dumps(trace.query_params, ensure_ascii=False, sort_keys=True),
                json.dumps(trace.returned_evidence_ids, ensure_ascii=False),
                trace.status,
                trace.detail,
                to_canonical_utc(trace.created_at),
            ),
        )
        self.conn.commit()

    def record_rsi_version(
        self,
        version_id: str,
        parent_version_id: Optional[str],
        rsi_round: int,
        proposal_summary: str,
        config: Dict[str, object],
        validation_metrics: Dict[str, object],
        status: RSIVersionStatus,
    ) -> None:
        self.conn.execute(
            """
            INSERT OR REPLACE INTO rsi_versions
            (version_id, parent_version_id, rsi_round, proposal_summary,
             config_json, validation_metrics_json, status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                version_id,
                parent_version_id,
                rsi_round,
                proposal_summary,
                json.dumps(config, ensure_ascii=False, sort_keys=True),
                json.dumps(validation_metrics, ensure_ascii=False, sort_keys=True),
                status,
                utc_now_iso(),
            ),
        )
        self.conn.commit()

    def get_evidence_meta(self, evidence_id: str) -> Optional[Tuple[str, str, Optional[str], Optional[float]]]:
        """Lookup (table_name, available_at, metric_name, metric_value) for deterministic auditing."""
        row = self.conn.execute(
            "SELECT available_at, close FROM bars WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        if row is not None:
            return ("bars", row["available_at"], "close", float(row["close"]))

        row = self.conn.execute(
            "SELECT available_at, metric_name, metric_value FROM filings WHERE evidence_id = ?",
            (evidence_id,),
        ).fetchone()
        if row is not None:
            return ("filings", row["available_at"], row["metric_name"], float(row["metric_value"]))

        row = self.conn.execute(
            "SELECT available_at FROM news WHERE evidence_id = ?", (evidence_id,)
        ).fetchone()
        if row is not None:
            return ("news", row["available_at"], None, None)

        return None

    def get_retrieved_evidence_ids(self, run_id: str, as_of_time: str) -> set[str]:
        canon = to_canonical_utc(as_of_time)
        rows = self.conn.execute(
            """
            SELECT returned_evidence_ids_json
            FROM audit_log
            WHERE run_id = ? AND as_of_time = ? AND status = 'ok'
            """,
            (run_id, canon),
        ).fetchall()
        seen: set[str] = set()
        for r in rows:
            seen.update(json.loads(r["returned_evidence_ids_json"]))
        return seen

    def list_trade_dates(self, start_date: str, end_date: str) -> List[str]:
        rows = self.conn.execute(
            """
            SELECT DISTINCT trade_date
            FROM bars
            WHERE trade_date >= ? AND trade_date <= ?
            ORDER BY trade_date ASC
            """,
            (start_date, end_date),
        ).fetchall()
        return [r["trade_date"] for r in rows]

    def list_tickers(self) -> List[str]:
        rows = self.conn.execute("SELECT DISTINCT ticker FROM bars ORDER BY ticker ASC").fetchall()
        return [r["ticker"] for r in rows]

    def get_forward_return(
        self, ticker: str, decision_date: str, horizon_bars: int = 1
    ) -> Optional[float]:
        """Evaluator-only: computes leak-free open[t] -> close[t + horizon - 1] return."""
        if horizon_bars < 1:
            raise ValueError("horizon_bars must be >= 1")
        rows = self.conn.execute(
            """
            SELECT trade_date, open, close
            FROM bars
            WHERE ticker = ? AND trade_date >= ?
            ORDER BY trade_date ASC
            LIMIT ?
            """,
            (ticker, decision_date, horizon_bars),
        ).fetchall()
        if len(rows) < horizon_bars or rows[0]["trade_date"] != decision_date:
            return None
        entry_open = float(rows[0]["open"])
        exit_close = float(rows[horizon_bars - 1]["close"])
        if entry_open <= 0:
            return None
        return (exit_close - entry_open) / entry_open


class PITDataGate:
    """Read-only, single-timestamp, budget-limited data gate exposed to Agents."""

    def __init__(
        self,
        store: PITStore,
        run_id: str,
        as_of_time: str,
        window_bounds: WindowBounds,
        allow_held_out: bool = False,
        max_calls: int = 20,
    ) -> None:
        window_bounds.validate_disjoint()
        self._store = store
        self.run_id = run_id
        self.as_of_time = to_canonical_utc(as_of_time)
        self.as_of_date = self.as_of_time[:10]
        self.window_bounds = window_bounds
        self.allow_held_out = allow_held_out
        self.max_calls = max_calls
        self.calls_used = 0

        self.window_mode: Optional[WindowMode] = window_bounds.classify_date(self.as_of_date)
        if self.window_mode == "held_out" and not self.allow_held_out:
            self._log(
                ticker=None,
                tool_name="gate_init",
                params={"as_of_date": self.as_of_date, "allow_held_out": False},
                returned=[],
                status="blocked_window",
                detail="Access to held_out window is forbidden during evolution/validation.",
            )
            raise HeldOutAccessError(
                f"Blocked access to held_out date {self.as_of_date} while allow_held_out=False."
            )

    def _log(
        self,
        ticker: Optional[str],
        tool_name: str,
        params: Dict[str, object],
        returned: List[str],
        status: str,
        detail: str = "",
    ) -> None:
        self._store.record_audit(
            AuditTrace(
                trace_id=str(uuid.uuid4()),
                run_id=self.run_id,
                ticker=ticker,
                tool_name=tool_name,
                as_of_time=self.as_of_time,
                query_params=params,
                returned_evidence_ids=returned,
                status=status,  # type: ignore[arg-type]
                detail=detail,
                created_at=utc_now_iso(),
            )
        )

    def _consume_budget(self, ticker: Optional[str], tool_name: str, params: Dict[str, object]) -> None:
        if self.calls_used >= self.max_calls:
            self._log(
                ticker=ticker,
                tool_name=tool_name,
                params=params,
                returned=[],
                status="blocked_budget",
                detail=f"Exceeded max_calls={self.max_calls}",
            )
            raise BudgetExceededError(
                f"Tool call budget exceeded ({self.calls_used}/{self.max_calls})."
            )
        self.calls_used += 1

    def get_bars(
        self,
        ticker: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 30,
    ) -> List[BarRecord]:
        params: Dict[str, object] = {
            "ticker": ticker,
            "start_date": start_date,
            "end_date": end_date,
            "limit": limit,
        }
        self._consume_budget(ticker, "get_bars", params)

        if end_date is not None and end_date > self.as_of_date:
            self._log(
                ticker,
                "get_bars",
                params,
                [],
                "blocked_lookahead",
                f"Requested end_date={end_date} > as_of_date={self.as_of_date}",
            )
            raise LookAheadViolationError(
                f"Look-ahead violation: end_date {end_date} > as_of_date {self.as_of_date}"
            )

        sql = """
            SELECT evidence_id, ticker, sector, trade_date, open, high, low, close, volume, available_at
            FROM bars
            WHERE ticker = ? AND available_at <= ?
        """
        args: List[object] = [ticker, self.as_of_time]
        if start_date is not None:
            sql += " AND trade_date >= ?"
            args.append(start_date)
        if end_date is not None:
            sql += " AND trade_date <= ?"
            args.append(end_date)
        sql += " ORDER BY trade_date DESC LIMIT ?"
        args.append(limit)

        rows = self._store.conn.execute(sql, args).fetchall()
        records = [BarRecord(**dict(r)) for r in reversed(rows)]
        self._log(ticker, "get_bars", params, [r.evidence_id for r in records], "ok")
        return records

    def get_filings(
        self,
        ticker: str,
        max_available_at: Optional[str] = None,
        limit: int = 20,
    ) -> List[FilingRecord]:
        params: Dict[str, object] = {
            "ticker": ticker,
            "max_available_at": max_available_at,
            "limit": limit,
        }
        self._consume_budget(ticker, "get_filings", params)

        if max_available_at is not None:
            req_ts = to_canonical_utc(max_available_at)
            if req_ts > self.as_of_time:
                self._log(
                    ticker,
                    "get_filings",
                    params,
                    [],
                    "blocked_lookahead",
                    f"Requested max_available_at={req_ts} > as_of_time={self.as_of_time}",
                )
                raise LookAheadViolationError(
                    f"Look-ahead violation: max_available_at {req_ts} > as_of_time {self.as_of_time}"
                )

        rows = self._store.conn.execute(
            """
            SELECT evidence_id, ticker, report_period, metric_name, metric_value, unit, available_at, source_ref
            FROM filings
            WHERE ticker = ? AND available_at <= ?
            ORDER BY available_at DESC, evidence_id ASC
            LIMIT ?
            """,
            (ticker, self.as_of_time, limit),
        ).fetchall()
        records = [FilingRecord(**dict(r)) for r in rows]
        self._log(ticker, "get_filings", params, [r.evidence_id for r in records], "ok")
        return records

    def get_news(
        self,
        ticker: str,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: int = 20,
    ) -> List[NewsRecord]:
        params: Dict[str, object] = {
            "ticker": ticker,
            "start_time": start_time,
            "end_time": end_time,
            "limit": limit,
        }
        self._consume_budget(ticker, "get_news", params)

        if end_time is not None:
            req_ts = to_canonical_utc(end_time)
            if req_ts > self.as_of_time:
                self._log(
                    ticker,
                    "get_news",
                    params,
                    [],
                    "blocked_lookahead",
                    f"Requested end_time={req_ts} > as_of_time={self.as_of_time}",
                )
                raise LookAheadViolationError(
                    f"Look-ahead violation: end_time {req_ts} > as_of_time {self.as_of_time}"
                )

        sql = """
            SELECT evidence_id, ticker, headline, summary, sentiment_hint, available_at, source_ref
            FROM news
            WHERE ticker = ? AND available_at <= ?
        """
        args: List[object] = [ticker, self.as_of_time]
        if start_time is not None:
            sql += " AND available_at >= ?"
            args.append(to_canonical_utc(start_time))
        if end_time is not None:
            sql += " AND available_at <= ?"
            args.append(to_canonical_utc(end_time))
        sql += " ORDER BY available_at DESC, evidence_id ASC LIMIT ?"
        args.append(limit)

        rows = self._store.conn.execute(sql, args).fetchall()
        records = [NewsRecord(**dict(r)) for r in rows]
        self._log(ticker, "get_news", params, [r.evidence_id for r in records], "ok")
        return records

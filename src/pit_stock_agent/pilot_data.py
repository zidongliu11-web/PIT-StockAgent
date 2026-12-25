"""Deterministic 3-Sector Pilot Dataset with Built-in Look-Ahead Traps.

Covers 3 sectors (科技 / 新能源 / 医药), 3 pilot tickers, and 30 trading days
split cleanly into evolution / validation / held_out windows, with realistic
financial filing publication lags and post-close news timestamps.
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from typing import List

from pit_stock_agent.pit_sandbox import PITStore
from pit_stock_agent.schemas import BarRecord, FilingRecord, NewsRecord, WindowBounds


PILOT_WINDOWS = WindowBounds(
    evolution_start="2025-09-01",
    evolution_end="2025-10-10",
    validation_start="2025-10-13",
    validation_end="2025-10-24",
    held_out_start="2025-10-27",
    held_out_end="2025-11-07",
)


def _trading_days(start: str, end: str) -> List[str]:
    cur = date.fromisoformat(start)
    stop = date.fromisoformat(end)
    days: List[str] = []
    while cur <= stop:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def seed_pilot_store(store: PITStore) -> WindowBounds:
    """Populate store with deterministic pilot bars, lagged filings, and timestamped news."""
    days = _trading_days("2025-09-01", "2025-11-07")
    tickers = [
        ("TECH_A", "科技", 100.0, 0.004, 0.015, 0.0),
        ("NEV_B", "新能源", 60.0, -0.002, 0.020, 1.3),
        ("MED_C", "医药", 45.0, 0.001, 0.012, 2.5),
    ]

    rng = random.Random(42)
    bars: List[BarRecord] = []
    for ticker, sector, base_price, drift, amp, phase in tickers:
        price = base_price
        for idx, d in enumerate(days):
            # Regime shift in held_out window (after idx >= 40) + deterministic daily noise
            regime = -1.0 if idx >= 40 else 1.0
            noise = rng.gauss(0.0, 0.016)
            step_ret = regime * drift + 0.45 * amp * math.sin(idx * 0.45 + phase) + noise
            open_gap = rng.gauss(0.0, 0.004)
            open_p = round(price * (1.0 + open_gap), 4)
            close_p = round(open_p * (1.0 + step_ret), 4)
            high_p = round(max(open_p, close_p) * (1.0 + abs(rng.gauss(0.0, 0.008))), 4)
            low_p = round(min(open_p, close_p) * (1.0 - abs(rng.gauss(0.0, 0.008))), 4)
            vol = round(1_000_000 * (1.0 + 0.3 * abs(math.cos(idx + phase))), 1)
            bars.append(
                BarRecord(
                    evidence_id=f"bar:{ticker}:{d}",
                    ticker=ticker,
                    sector=sector,
                    trade_date=d,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    volume=vol,
                    available_at=f"{d}T16:00:00Z",  # Available strictly after market close
                )
            )
            price = close_p

    # Filings with realistic disclosure lag:
    # Q2 (ended 2025-06-30) disclosed 2025-08-25 -> available from day 1.
    # Q3 (ended 2025-09-30) disclosed AFTER 2025-10-15 / 2025-10-28 -> look-ahead trap!
    filings = [
        FilingRecord(
            evidence_id="filing:TECH_A:2025Q2:rev_yoy",
            ticker="TECH_A",
            report_period="2025-Q2",
            metric_name="revenue_yoy",
            metric_value=0.24,
            unit="ratio",
            available_at="2025-08-25T16:30:00Z",
            source_ref="open_exchange_filing_2025Q2",
        ),
        FilingRecord(
            evidence_id="filing:TECH_A:2025Q3:rev_yoy",
            ticker="TECH_A",
            report_period="2025-Q3",
            metric_name="revenue_yoy",
            metric_value=0.31,
            unit="ratio",
            available_at="2025-10-28T16:30:00Z",  # Strictly in held_out!
            source_ref="open_exchange_filing_2025Q3",
        ),
        FilingRecord(
            evidence_id="filing:NEV_B:2025Q2:rev_yoy",
            ticker="NEV_B",
            report_period="2025-Q2",
            metric_name="revenue_yoy",
            metric_value=-0.05,
            unit="ratio",
            available_at="2025-08-26T16:30:00Z",
            source_ref="open_exchange_filing_2025Q2",
        ),
        FilingRecord(
            evidence_id="filing:NEV_B:2025Q3:rev_yoy",
            ticker="NEV_B",
            report_period="2025-Q3",
            metric_name="revenue_yoy",
            metric_value=0.14,
            unit="ratio",
            available_at="2025-10-16T16:30:00Z",  # Disclosed mid-validation
            source_ref="open_exchange_filing_2025Q3",
        ),
        FilingRecord(
            evidence_id="filing:MED_C:2025Q2:rev_yoy",
            ticker="MED_C",
            report_period="2025-Q2",
            metric_name="revenue_yoy",
            metric_value=0.11,
            unit="ratio",
            available_at="2025-08-27T16:30:00Z",
            source_ref="open_exchange_filing_2025Q2",
        ),
    ]

    # Timestamped news including pre-open vs post-close trap on 2025-09-15
    news = [
        NewsRecord(
            evidence_id="news:TECH_A:20250915_pre",
            ticker="TECH_A",
            headline="TECH_A secures cloud accelerator supply agreement",
            summary="Public morning notice confirms Q4 shipment visibility.",
            sentiment_hint="positive",
            available_at="2025-09-15T08:15:00Z",  # Visible at 09:00 decision
            source_ref="public_wire",
        ),
        NewsRecord(
            evidence_id="news:TECH_A:20250915_post",
            ticker="TECH_A",
            headline="Post-close margin guidance revision",
            summary="Published after market close; must NOT leak into 09:00 decision.",
            sentiment_hint="negative",
            available_at="2025-09-15T16:30:00Z",  # Post-close trap!
            source_ref="public_wire",
        ),
        NewsRecord(
            evidence_id="news:NEV_B:20251015_pre",
            ticker="NEV_B",
            headline="NEV_B battery utilization improves in September",
            summary="Industry association monthly public stats.",
            sentiment_hint="positive",
            available_at="2025-10-15T08:00:00Z",
            source_ref="public_wire",
        ),
        NewsRecord(
            evidence_id="news:MED_C:20251020_pre",
            ticker="MED_C",
            headline="MED_C clinical trial enrollment reaches milestone",
            summary="Public registry update.",
            sentiment_hint="positive",
            available_at="2025-10-20T08:10:00Z",
            source_ref="public_wire",
        ),
    ]

    store.insert_bars(bars)
    store.insert_filings(filings)
    store.insert_news(news)
    return PILOT_WINDOWS

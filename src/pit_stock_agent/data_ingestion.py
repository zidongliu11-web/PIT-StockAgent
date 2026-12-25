"""Real Public Open-World A-Share Point-in-Time (PIT) Data Ingestion.

Fetches compliant public daily OHLCV bars, quarterly financial summaries with
exact official disclosure dates (NOTICE_DATE), and public corporate notices
for a 4-sector, 20-stock representative A-share universe.

Strict Point-in-Time timestamps (UTC):
- Daily OHLCV bar on `trade_date`: available_at = `{trade_date}T07:30:00Z` (15:30 CST, post-close).
- Pre-open decision timestamp: `{trade_date}T01:00:00Z` (09:00 CST, strictly before 09:30 open).
- Quarterly filing & corporate notice: available_at = `{notice_date}T12:00:00Z` (20:00 CST on disclosure date),
  ensuring disclosures are ONLY visible starting from the next morning's pre-open decision.

Disclaimer: Strictly for academic research and open-source benchmarking. Not investment advice.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import httpx

from pit_stock_agent.pit_sandbox import PITStore
from pit_stock_agent.schemas import BarRecord, FilingRecord, NewsRecord, WindowBounds


@dataclass(frozen=True)
class TickerSpec:
    ticker: str
    secid: str  # Eastmoney secid: 1=SH, 0=SZ
    name: str
    sector: str


# 4 representative sectors x 5 liquid leaders = 20 tickers (matches Topic 4.2 spec: 3-5 sectors, 20-30 tickers)
REAL_UNIVERSE: List[TickerSpec] = [
    # 科技 (5)
    TickerSpec("002415", "0.002415", "海康威视", "科技"),
    TickerSpec("000063", "0.000063", "中兴通讯", "科技"),
    TickerSpec("603501", "1.603501", "韦尔股份", "科技"),
    TickerSpec("002230", "0.002230", "科大讯飞", "科技"),
    TickerSpec("688981", "1.688981", "中芯国际", "科技"),
    # 新能源 (5)
    TickerSpec("300750", "0.300750", "宁德时代", "新能源"),
    TickerSpec("002594", "0.002594", "比亚迪", "新能源"),
    TickerSpec("601012", "1.601012", "隆基绿能", "新能源"),
    TickerSpec("300274", "0.300274", "阳光电源", "新能源"),
    TickerSpec("600438", "1.600438", "通威股份", "新能源"),
    # 消费 (5)
    TickerSpec("600519", "1.600519", "贵州茅台", "消费"),
    TickerSpec("000858", "0.000858", "五粮液", "消费"),
    TickerSpec("000333", "0.000333", "美的集团", "消费"),
    TickerSpec("600887", "1.600887", "伊利股份", "消费"),
    TickerSpec("603288", "1.603288", "海天味业", "消费"),
    # 医药 (5)
    TickerSpec("600276", "1.600276", "恒瑞医药", "医药"),
    TickerSpec("300760", "0.300760", "迈瑞医疗", "医药"),
    TickerSpec("603259", "1.603259", "药明康德", "医药"),
    TickerSpec("000538", "0.000538", "云南白药", "医药"),
    TickerSpec("300015", "0.300015", "爱尔眼科", "医药"),
]

REAL_WINDOWS = WindowBounds(
    evolution_start="2025-09-01",
    evolution_end="2026-03-31",
    validation_start="2026-04-01",
    validation_end="2026-07-31",
    held_out_start="2026-08-01",
    held_out_end="2026-11-30",
)

TICKER_META: Dict[str, TickerSpec] = {t.ticker: t for t in REAL_UNIVERSE}

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://quote.eastmoney.com/",
}


def _quarter_label(report_date_str: str) -> str:
    d = report_date_str[:10]
    year, month = d[:4], d[5:7]
    q_map = {"03": "Q1", "06": "Q2", "09": "Q3", "12": "Q4"}
    return f"{year}-{q_map.get(month, month)}"


def fetch_kline_bars(
    client: httpx.Client,
    spec: TickerSpec,
    beg: str = "20250701",
    end: str = "20261130",
) -> List[BarRecord]:
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        f"?secid={spec.secid}"
        "&fields1=f1,f2,f3,f4,f5,f6"
        "&fields2=f51,f52,f53,f54,f55,f56"
        f"&klt=101&fqt=1&beg={beg}&end={end}"
    )
    resp = client.get(url)
    resp.raise_for_status()
    payload = resp.json()
    klines = (payload.get("data") or {}).get("klines") or []
    records: List[BarRecord] = []
    for line in klines:
        parts = line.split(",")
        if len(parts) < 6:
            continue
        trade_date = parts[0]
        o, c, h, l, vol = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]))
        if o <= 0 or c <= 0:
            continue
        records.append(
            BarRecord(
                evidence_id=f"bar:{spec.ticker}:{trade_date}",
                ticker=spec.ticker,
                sector=spec.sector,
                trade_date=trade_date,
                open=o,
                high=h,
                low=l,
                close=c,
                volume=vol,
                available_at=f"{trade_date}T07:30:00Z",  # 15:30 CST post-close
            )
        )
    return records


def fetch_pit_filings(client: httpx.Client, spec: TickerSpec, page_size: int = 10) -> List[FilingRecord]:
    url = (
        "https://datacenter-web.eastmoney.com/api/data/v1/get"
        "?reportName=RPT_LICO_FN_CPD"
        "&columns=SECURITY_CODE,SECURITY_NAME_ABBR,REPORTDATE,NOTICE_DATE,"
        "TOTAL_OPERATE_INCOME,YSTZ,PARENT_NETPROFIT,SJLTZ,WEIGHTAVG_ROE"
        f'&filter=(SECURITY_CODE%3D%22{spec.ticker}%22)'
        f"&pageNumber=1&pageSize={page_size}&sortColumns=REPORTDATE&sortTypes=-1"
    )
    resp = client.get(url)
    resp.raise_for_status()
    rows = ((resp.json().get("result") or {}).get("data")) or []
    records: List[FilingRecord] = []
    for row in rows:
        report_dt = str(row.get("REPORTDATE") or "")[:10]
        notice_dt = str(row.get("NOTICE_DATE") or "")[:10]
        if len(report_dt) != 10 or len(notice_dt) != 10:
            continue
        # Strict PIT sanity guard: disclosure date MUST be >= report period end date
        if notice_dt < report_dt:
            continue
        q_label = _quarter_label(report_dt)
        avail_at = f"{notice_dt}T12:00:00Z"  # 20:00 CST on disclosure date -> visible next pre-open

        metric_specs = [
            ("revenue_yoy", row.get("YSTZ"), "ratio"),
            ("net_profit_yoy", row.get("SJLTZ"), "ratio"),
            ("roe", row.get("WEIGHTAVG_ROE"), "ratio"),
        ]
        for m_name, raw_val, unit in metric_specs:
            if raw_val is None:
                continue
            val_ratio = round(float(raw_val) / 100.0, 6)
            records.append(
                FilingRecord(
                    evidence_id=f"filing:{spec.ticker}:{q_label}:{m_name}",
                    ticker=spec.ticker,
                    report_period=q_label,
                    metric_name=m_name,
                    metric_value=val_ratio,
                    unit=unit,
                    available_at=avail_at,
                    source_ref=f"exchange_disclosure:{notice_dt}",
                )
            )
    return records


def _classify_notice_sentiment(title: str) -> str:
    pos_kw = ("增长", "预增", "回购", "分红", "中标", "获批", "增持", "盈利", "突破")
    neg_kw = ("减持", "预减", "亏损", "问询", "处罚", "诉讼", "终止", "下降", "风险提示")
    if any(k in title for k in neg_kw):
        return "negative"
    if any(k in title for k in pos_kw):
        return "positive"
    return "neutral"


def fetch_public_notices(client: httpx.Client, spec: TickerSpec, page_size: int = 25) -> List[NewsRecord]:
    url = (
        "https://np-anotice-stock.eastmoney.com/api/security/ann"
        f"?sr=-1&page_size={page_size}&page_index=1&ann_type=A&stock_list={spec.ticker}"
    )
    try:
        resp = client.get(url)
        resp.raise_for_status()
        items = ((resp.json().get("data") or {}).get("list")) or []
    except Exception:
        return []

    records: List[NewsRecord] = []
    for idx, item in enumerate(items):
        title = str(item.get("title") or "").strip()
        notice_dt = str(item.get("notice_date") or "")[:10]
        if not title or len(notice_dt) != 10:
            continue
        art_code = str(item.get("art_code") or f"{idx}")
        sentiment = _classify_notice_sentiment(title)
        records.append(
            NewsRecord(
                evidence_id=f"notice:{spec.ticker}:{art_code}",
                ticker=spec.ticker,
                headline=title,
                summary=f"[{spec.name} {spec.sector}] 交易所公开公告（披露日 {notice_dt}）：{title}",
                sentiment_hint=sentiment,  # type: ignore[arg-type]
                available_at=f"{notice_dt}T12:00:00Z",  # Conservative evening timestamp -> next pre-open
                source_ref=f"exchange_ann:{art_code}",
            )
        )
    return records


def ingest_real_universe(
    db_path: str | Path,
    universe: List[TickerSpec] = REAL_UNIVERSE,
    beg: str = "20250701",
    end: str = "20261130",
) -> Tuple[int, int, int]:
    """Fetch and persist real PIT bars, filings, and notices into SQLite."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = PITStore(db_path)

    total_bars = 0
    total_filings = 0
    total_notices = 0

    with httpx.Client(headers=_HEADERS, timeout=15.0) as client:
        for spec in universe:
            bars = fetch_kline_bars(client, spec, beg=beg, end=end)
            filings = fetch_pit_filings(client, spec, page_size=12)
            notices = fetch_public_notices(client, spec, page_size=25)
            store.insert_bars(bars)
            store.insert_filings(filings)
            store.insert_news(notices)
            total_bars += len(bars)
            total_filings += len(filings)
            total_notices += len(notices)
            time.sleep(0.08)

    store.close()
    return total_bars, total_filings, total_notices


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest real compliant A-share PIT dataset into SQLite.")
    parser.add_argument("--db", default="data/pit_market.db", help="Target SQLite path")
    args = parser.parse_args()
    b, f, n = ingest_real_universe(args.db)
    print(f"Ingested real PIT dataset into {args.db}: bars={b}, filings={f}, notices={n}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DB_PATH="${PIT_DB_PATH:-data/pit_market.db}"
REPORT_DIR="${PIT_REPORT_DIR:-reports}"
REPORT_JSON="${REPORT_DIR}/benchmark_report.json"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

echo "================================================================"
echo "PIT-StockAgent (Topic 4.2) End-to-End Reproducibility Suite"
echo "================================================================"

echo "[1/5] Running full unit & integration test suite..."
PYTHONPATH=src python3 -m unittest discover -s tests -v

echo "[2/5] Verifying Point-in-Time SQLite database (${DB_PATH})..."
if [[ ! -f "$DB_PATH" ]]; then
  echo "  Database not found at ${DB_PATH}; ingesting public A-share PIT dataset..."
  PYTHONPATH=src python3 -m pit_stock_agent.data_ingestion --db "$DB_PATH"
fi

PYTHONPATH=src python3 - "$DB_PATH" <<'PY'
import sqlite3
import sys

db_path = sys.argv[1]
conn = sqlite3.connect(db_path)
bars = conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
filings = conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0]
news = conn.execute("SELECT COUNT(*) FROM news").fetchone()[0]
tickers = conn.execute("SELECT COUNT(DISTINCT ticker) FROM bars").fetchone()[0]
rows = conn.execute("SELECT evidence_id, report_period, available_at FROM filings").fetchall()
conn.close()

assert tickers >= 20, f"Expected >=20 tickers, got {tickers}"
assert bars >= 5000, f"Expected >=5000 bars, got {bars}"
assert filings >= 200, f"Expected >=200 filings, got {filings}"
q_end = {"Q1": "03-31", "Q2": "06-30", "Q3": "09-30", "Q4": "12-31"}
for eid, rp, avail in rows:
    y, q = rp.split("-")
    assert avail[:10] >= f"{y}-{q_end[q]}", f"PIT lag violation: {eid} {avail} < {rp}"
print(f"  DB OK: tickers={tickers}, bars={bars}, filings={filings}, notices={news}, lag_violations=0")
PY

echo "[3/5] Running 5-way ablation + 3-round controlled RSI benchmark (Run 1/2)..."
PYTHONPATH=src python3 -m pit_stock_agent.rsi_engine --db "$DB_PATH" --report-dir "$REPORT_DIR"
SHA_RUN1="$(sha256_file "$REPORT_JSON")"
echo "  Run 1 SHA256 (${REPORT_JSON}): ${SHA_RUN1}"

echo "[4/5] Running 5-way ablation + 3-round controlled RSI benchmark (Run 2/2)..."
PYTHONPATH=src python3 -m pit_stock_agent.rsi_engine --db "$DB_PATH" --report-dir "$REPORT_DIR"
SHA_RUN2="$(sha256_file "$REPORT_JSON")"
echo "  Run 2 SHA256 (${REPORT_JSON}): ${SHA_RUN2}"

if [[ "$SHA_RUN1" != "$SHA_RUN2" ]]; then
  echo "ERROR: Reproducibility digest mismatch! Run1=${SHA_RUN1} != Run2=${SHA_RUN2}" >&2
  exit 1
fi
echo "  REPRODUCIBILITY VERIFIED: IDENTICAL SHA256 = ${SHA_RUN1}"

echo "[5/5] Running Pure-Google Gemini 3-config benchmark (--dry-run CI check)..."
PYTHONPATH=src python3 -m pit_stock_agent.gemini_benchmark \
  --db "$DB_PATH" \
  --window validation \
  --dry-run \
  --report-dir "$REPORT_DIR"

echo "================================================================"
echo "ALL CHECKS PASSED"
echo "  benchmark_report.json SHA256 (2x identical): ${SHA_RUN1}"
echo "================================================================"

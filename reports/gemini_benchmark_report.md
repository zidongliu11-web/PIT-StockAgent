# Pure-Google Gemini Multi-Config Benchmark Report

- **Provider**: `Google Gemini API (generativelanguage.googleapis.com)`
- **Execution Mode**: `dry_run`
- **Evaluation Window**: `validation`

| Config | DirAcc | RankIC | Sharpe | MaxDD | ProcessScore | Leakage | Total Tokens | Token Ratio | Est. Cost (USD) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gemini-2.5-flash-base` | 48.53% | 0.1112 | +1.74 | 2.10% | 1.00 | 0 | 373214 | 1.00x | $0.087322 | 1.24 |
| `gemini-2.5-flash-single-reflection` | 46.76% | 0.1332 | +2.57 | 1.95% | 1.00 | 0 | 806771 | 2.16x | $0.184653 | 1.20 |
| `gemini-2.5-flash-rsi-memory` | 43.24% | 0.1075 | +2.83 | 0.70% | 1.00 | 0 | 427090 | 1.14x | $0.098570 | 1.17 |

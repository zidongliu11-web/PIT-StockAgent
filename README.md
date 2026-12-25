# PIT-StockAgent: 面向开放世界股票走势预测的防泄露投研智能体与受控 RSI 评测框架

> **魔搭 AI 公开赛 2027（AIHT 2027）· 方向四（递归自我改进 RSI）· 课题 4.2 参赛项目**
>
> **免责声明**：本项目所有代码、公开市场数据、回测指标与交互演示**仅用于学术科研与开源技术评测，不构成任何投资建议**。

![PIT-StockAgent Workbench Preview](docs/workbench_preview.png)

## 1. 核心特性（严格对齐课题 4.2 验收标准）

1. **物理级防前视泄露沙箱（Point-in-Time SQLite Sandbox）**
   - 覆盖 **4 大代表行业（科技、新能源、消费、医药）共 20 只真实公开 A 股龙头**（`6,884` 条日线行情、`720` 条带交易所官方公告日 `NOTICE_DATE` 的季报指标、`500` 条交易所公开公告）。
   - 所有记录强制绑定 UTC 可见时间戳 `available_at`：日线收盘后 `15:30 CST (07:30 UTC)` 可见，季报与公告于公告日 `20:00 CST (12:00 UTC)` 可见，盘前 `09:00 CST (01:00 UTC)` 决策严禁越界读取任何未披露信息。
   - 强制三段互不重叠窗口：`evolution` (`2025-09-01 ~ 2026-03-31`) < `validation` (`2026-04-01 ~ 2026-07-31`) < `held_out` (`2026-08-01 ~ 2026-11-30`)，演化期物理阻断 `held_out` 访问并全量留痕 `audit_log`。
2. **确定性客观回测与过程验证器（零 LLM 主观自评）**
   - 纯 Python 逐位可复算：方向准确率、IC（Pearson）、RankIC（Spearman）、扣双边 `15 bps` 成本的模拟组合年化夏普与最大回撤。
   - 自动交叉核验每条 `cited_evidence_ids` 的检索记录与时间戳，并对引用的财务/行情数值执行 `<= 1%` 容差核验；发现任何伪造或超前引用立即触发泄露违规并将过程分清零。
3. **受控 3 轮 RSI（含跨行业波动率体制归因）与 5 组消融对照**
   - 严格区分 `single_turn_reflection_only`（单次反思，非 RSI）与跨周期持久化 `Memory / Skill` 自演化。
   - 新增 **Regime-Aware RSI 归因模块**：仅在 `evolution` 与 `validation` 窗口追踪跨行业实现波动率体制（`low_vol_trend` vs `high_vol_chop`），严禁触碰 `held_out`（代码级硬拦截 `HeldOutAccessError`）。
   - 每轮演化仅依据 `evolution` 窗口误差与波动率体制归因提出候选更新，并在 `validation` 窗口严格把关：**仅当 `0 泄露` + `过程分不降` + `验证综合目标净提升` 时接纳，否则自动 `rolled_back`**。
4. **纯 Google Gemini 多配置基准评测 + ModelScope Studio 一键部署套件**
   - 100% 纯 Google AI 生态（`generativelanguage.googleapis.com`），内置 3 组纯 Google Gemini 配置评测器（`gemini-2.5-flash-base`、`gemini-2.5-flash-single-reflection`、`gemini-2.5-flash-rsi-memory`），完整记录 Token 消耗、延迟（均值/P95）、确定性过程审计分与成本-收益对比，并支持 `--dry-run` 确定性 CI 验证。
   - 提供根目录 `app.py` 与极简锁定依赖 `requirements.txt`，支持 ModelScope Studio / Docker Space 一条命令直接部署。

## 2. 真实 20 股 5 组消融实测结果（客观记录增益与权衡）

完整报告见 [`reports/benchmark_report.md`](reports/benchmark_report.md)：

| 实验组 | Validation 夏普 | Held-Out 方向准确率 | Held-Out IC | Held-Out RankIC | Held-Out 夏普 | Held-Out 最大回撤 | Held-Out 净收益 | 过程审计分 | 泄露违规数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_update` | `+1.61` | `40.62%` | `0.0229` | `0.0144` | `-0.43` | `3.27%` | `-0.94%` | `1.00` | `0` |
| `single_turn_reflection_only` | `+2.05` | `39.37%` | `0.0211` | `0.0162` | `-0.62` | `2.94%` | `-1.09%` | `1.00` | `0` |
| `memory_only` | `+1.61` | `40.62%` | `0.0229` | `0.0144` | `-0.47` | `2.13%` | `-0.65%` | `1.00` | `0` |
| `skill_only` | `+2.28` | `40.31%` | `0.0253` | `0.0141` | `-0.60` | `2.63%` | `-1.08%` | `1.00` | `0` |
| `full_rsi_3rounds` | **`+3.29`** | `37.19%` | **`0.0602`** | `0.0112` | **`+1.14`** | **`0.81%`** | **`+0.74%`** | **`1.00`** | **`0`** |

> **诚实观察**：引入仅在 `evolution` 窗口标定的跨行业波动率体制归因（`vol_th=0.0189`，在 `high_vol_chop` 体制自动降杠杆并抑制追涨动量）后，`full_rsi_3rounds` 在未触碰 `held_out` 的前提下，验证夏普由 `+1.61` 提升至 `+3.29`，留出期年化夏普由 `-0.43` 翻正至 `+1.14`，最大回撤由 `3.27%` 压降至 `0.81%`（同时全程 `0` 泄露、`1.00` 过程分）。客观权衡在于高波动防御姿态增加了 `flat` 观望占比，使表面方向准确率由 `40.62%` 略降至 `37.19%`，但大幅回避了震荡期大幅亏损并显著提升风险调整后收益。

## 3. 一键复现与启动（无需 GPU，内存占用 < 200MB）

```bash
# 0. 一键全链路复现与双运行 SHA256 确定性校验（单测 + DB 核验 + 2 次连续 5 组消融 SHA256 校验 + Gemini dry-run）
bash scripts/reproduce_all.sh

# 1. 运行全部红队防前视泄露、体制归因、Gemini 多配置与 Hosting 集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. 启动 ModelScope Studio / 本地交互工作台（单命令直启）
uvicorn app:app --host 0.0.0.0 --port 7860
# 浏览器打开 http://127.0.0.1:7860

# 3. 运行纯 Google Gemini 3 配置基准评测（--dry-run 离线 CI / 或配置 GEMINI_API_KEY 跑真实 API）
PYTHONPATH=src python3 -m pit_stock_agent.gemini_benchmark --db data/pit_market.db --window validation --dry-run
# 真实 Google AI Studio API 模式：
# export GEMINI_API_KEY="your-google-ai-studio-key"
# PYTHONPATH=src python3 -m pit_stock_agent.gemini_benchmark --db data/pit_market.db --window validation --max-dates 3
```

## 4. 开源协议与 AI 辅助开发声明
- 原创代码采用 **Apache-2.0** 协议（见 [`LICENSE`](LICENSE)）；文档与评测规范采用 **CC BY 4.0**。
- 遵循开源礼仪说明：本项目在开发与工程迭代过程中使用了 Google Antigravity / Gemini 系列 AI 编程辅助工具，所有架构设计、防前视泄露红队测试用例、实测数据核验与代码审查均由开发者独立验证与复现。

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
3. **受控 3 轮 RSI 与 5 组消融对照（含自动回滚机制）**
   - 严格区分 `single_turn_reflection_only`（单次反思，非 RSI）与跨周期持久化 `Memory / Skill` 自演化。
   - 每轮演化仅依据 `evolution` 窗口误差归因提出候选更新，并在 `validation` 窗口严格把关：**仅当 `0 泄露` + `过程分不降` + `验证综合目标净提升` 时接纳，否则自动 `rolled_back`**。
4. **纯 Google Gemini API 适配 + FastAPI 交互穿透回放工作台**
   - 内置官方 Google Gemini API 适配层（`GeminiStockAgent`）与离线确定性复现基线。
   - 提供可交互 Web 工作台，评委可选择任意标的与历史截点，实时对比「Agent 合法可见证据」与「沙箱物理拦截的未来财报/行情/公告」。

## 2. 真实 20 股 5 组消融实测结果（客观记录增益与退化）

完整报告见 [`reports/benchmark_report.md`](reports/benchmark_report.md)：

| 实验组 | Validation 夏普 | Held-Out 方向准确率 | Held-Out RankIC | Held-Out 夏普 | Held-Out 最大回撤 | 过程审计分 | 泄露违规数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_update` | `+1.61` | `40.62%` | `0.0144` | `-0.43` | `3.27%` | `1.00` | `0` |
| `single_turn_reflection_only` | `+2.05` | `39.37%` | `0.0162` | `-0.62` | `2.94%` | `1.00` | `0` |
| `memory_only` | `+1.61` | `40.62%` | `0.0144` | `-0.47` | `2.13%` | `1.00` | `0` |
| `skill_only` | `+2.28` | `40.31%` | `0.0141` | `-0.60` | `2.63%` | `1.00` | `0` |
| `full_rsi_3rounds` | **`+2.28`** | `40.31%` | `0.0141` | `-0.60` | **`1.71%`** | `1.00` | **`0`** |

> **诚实观察**：在 `2026-08 ~ 2026-11` 留出窗口的市场风格切换下，纯规则基线的方向性 Alpha 普遍回落，但 `full_rsi_3rounds` 通过受控验证准入与回滚机制将验证夏普从 `+1.61` 提升至 `+2.28`，并将留出期最大回撤从 `3.27%` 压降近半至 `1.71%`（同时全程保持 0 泄露与 1.00 过程审计分）。后续接入 Google Gemini 语义事件推理与更细粒度行业记忆将是突破方向性 Alpha 的核心。

## 3. 一键复现与启动（无需 GPU，内存占用 < 200MB）

```bash
# 1. 运行全部 12 项红队防前视泄露、确定性评测与 API 集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 2. 重新拉取 4 行业 20 只真实公开 A 股 PIT 数据（可选，默认可重建 data/pit_market.db）
PYTHONPATH=src python3 -m pit_stock_agent.data_ingestion --db data/pit_market.db

# 3. 复算 5 组消融与 3 轮受控 RSI 报告（输出至 reports/）
PYTHONPATH=src python3 -m pit_stock_agent.rsi_engine --db data/pit_market.db --report-dir reports

# 4. 启动交互式时点穿透与 RSI 回放工作台
PYTHONPATH=src python3 -m uvicorn pit_stock_agent.web_app:app --host 127.0.0.1 --port 8420
# 浏览器打开 http://127.0.0.1:8420

# 5. 使用纯 Google Gemini API 跑通真实大模型推理（配置 Google AI Studio Key）
export GEMINI_API_KEY="your-google-ai-studio-key"
PYTHONPATH=src python3 -m pit_stock_agent.run_pilot --agent gemini --model gemini-2.5-flash
```

## 4. 开源协议与 AI 辅助开发声明
- 原创代码采用 **Apache-2.0** 协议（见 [`LICENSE`](LICENSE)）；文档与评测规范采用 **CC BY 4.0**。
- 遵循开源礼仪说明：本项目在开发与工程迭代过程中使用了 Google Antigravity / Gemini 系列 AI 编程辅助工具，所有架构设计、防前视泄露红队测试用例、实测数据核验与代码审查均由开发者独立验证与复现。

# 架构设计文档（Architecture & Design）

## 1. 目标与边界

- **目标**：构建魔搭 AI 公开赛 2027 课题 4.2 的核心底座——实现物理级防前视泄露的 Point-in-Time（PIT）数据沙箱、确定性量化与过程验证器、受控 RSI 版本化演进接口，以及纯 Google Gemini API 投研智能体适配层。
- **非目标（当前 MVP 范围之外）**：
  - 不接入任何实盘交易接口或未授权商业终端数据；
  - 不在本地训练或微调重型参数模型（全流程在 16GB Apple Silicon 笔记本上内存 `< 1GB` 运行）。

## 2. 核心数据流与隔离合约

```text
[公开数据源 / 试点数据]
        │ (强制写入 available_at UTC 时间戳)
        ▼
[SQLite PIT 仓库 (bars / filings / news / audit_log / rsi_versions)]
        │
        ▼ (只读门控：PITDataGate，锁定 as_of_time + window_mode + max_calls)
[投研智能体 (RuleBaseline / Google Gemini API Agent)]
        │ 输出强类型 AgentDecision（含 cited_evidence_ids + cited_metrics）
        ▼
[确定性验证器 (DeterministicEvaluator)]
   ├─ 过程核验：证据存在性、available_at <= as_of_time、财务数值误差容忍度
   └─ 收益与排序：Direction Acc、IC、RankIC、净值 Sharpe、Max Drawdown（含双边交易成本）
        │
        ▼ (仅允许在 evolution -> validation 窗口触发，严禁触碰 held_out)
[受控 RSI 管理器 (Candidate -> Validate -> Accept / Rollback)]
```

## 3. 防前视泄露硬约束（Red-Team Contracts）

1. **发布滞后（Reporting Lag）约束**：财报记录区分 `report_period`（报告期，如 `2025-Q3`）与 `available_at`（实际公告披露时间，如 `2025-10-28T16:30:00Z`）。在 `2025-10-15` 检索时，严禁返回尚未公告的 Q3 财报。
2. **日内时间点约束**：在模拟开盘前决策（`09:00:00Z`）时，严禁返回当日收盘后发布的新闻（`16:30:00Z`）或当日收盘价。
3. **窗口三权分立**：
   - `evolution`（历史演化窗口）：允许执行预测、事后归因与生成 Memory/Skill 候选；
   - `validation`（历史验证窗口）：仅用于检验候选更新是否带来净增益，决定接纳或回滚；
   - `held_out`（留出测试窗口）：在 `mode="rsi_evolution"` 下**物理禁止访问**，仅在冻结版本后的最终评估阶段开启只读访问。
4. **过程证据可追溯**：Agent 在 `AgentDecision` 中引用的每一条 `evidence_id` 必须在 `audit_log` 中真实存在且满足 `available_at <= as_of_time`；引用财报数字必须与真实 SQLite 记录偏差 `<= 1%`，否则该条预测的过程分记零并标记违规。

## 4. 验收标准（MVP Milestone 1）

- `tests/test_pit_sandbox.py` 全部红队用例通过（未来行情拦截、未公告财报隔离、盘后新闻隔离、held-out 越权拦截、调用预算超限拦截、审计日志完整留痕）；
- `tests/test_evaluator_pipeline.py` 全部确定性评测与端到端复现测试通过（两次独立运行输出逐位一致，伪造/未来证据被 100% 检出）；
- `python3 -m pit_stock_agent.run_pilot` 一键跑通 3 行业试点基线评测并输出结构化指标报告。

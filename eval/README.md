# PDF 抽取 Agent 单案例评测

该评测器是独立的轻量 Python 实现，不依赖 OpenAI Evals，也不会在默认情况下调用模型。所有评测文件在 agent/eval 中，Agent 原有代码和抽取逻辑不变。

## 案例

cases.jsonl 包含五个起始案例：单文件 ST 抽取、结果列表、DIR 引脚查询、不存在的封装、缺失输入。每行说明用户任务、预期工具/参数/返回和人工检查要求。查询示例基于运行 20261206_204804_0f213823 的既有输出；如果结果被移动或更新，需要核实并修改案例，不能将程序输出当作 PDF 事实标准答案。

## 离线评测已有日志

    cd /root/autodl-tmp
    source MinerU/.venv/bin/activate
    python agent/eval/evaluate.py --list
    python agent/eval/evaluate.py --case extract_st --trace agent/runs/20261206_204804_0f213823/events.jsonl

可在后面加 --output agent/eval/reports/extract_st.json 保存报告。输出包括 automated_status、各条规则、人工复核状态和日志路径。passed 只表示自动规则通过；manual_review_status 为 pending 表示尚未核对答案与 PDF。

## 运行一条新案例

以下只执行一条，不提供批量入口。--run 会真实调用 GLM；extract_st 还会调用解析程序和语义分类，可能收费或占用 GPU。使用前请确认已获授权并在正确环境加载项目配置：

    cd /root/autodl-tmp
    source .env
    source MinerU/.venv/bin/activate
    python agent/eval/evaluate.py --case query_dir --run --output agent/eval/reports/query_dir.json

不要在没有授权时运行收费测试。运行失败但 Agent 没有返回完整日志时，评测器提示未完成，不计为通过。

## 局限

自动规则只检查运行是否结束、工具和参数是否匹配、工具返回值；最终自然语言表达和抽取事实准确性需要人工审核。案例是起始样本，不代表统计上可靠的准确率。记录可能包含文件路径和任务内容，不要包含或分享 API 密钥。

## EvalScope 多轮 Agent 评测（独立入口）

`langgraph_eval.py` 使用 EvalScope 的自定义基准和评分接口，驱动与网页相同的 LangGraph 图。不要将旧 `agent.py` 单轮案例的结果与本入口混称。

首次安装到独立环境（不修改 Agent 运行环境）：

```bash
cd /root/autodl-tmp/agent
.venv/bin/python -m venv eval/.venv
eval/.venv/bin/pip install -r eval/requirements.txt
```

默认运行模拟模型，调用实际图和合成引脚数据，不产生模型费用、不抽取 PDF：

```bash
cd /root/autodl-tmp/agent
eval/.venv/bin/python eval/langgraph_eval.py
```

评测单个案例（模拟模式）：

```bash
eval/.venv/bin/python eval/langgraph_eval.py --case multi_turn
```

如要实际使用 `config.json` 中配置的 GLM，可明确运行一条案例：

```bash
eval/.venv/bin/python eval/langgraph_eval.py --live --case multi_turn
```

`--live` 会调用真实模型并可能收费，必须指定单案例；测试仍使用合成封装和引脚，不执行真实 PDF 抽取。EvalScope 配置中的 `mock_llm` 只是框架运行的占位模型；实际 Agent 根据 `--live` 选择真实 GLM 或模拟实现，不能把模拟通过率当成 GLM 的能力。案例位于 `cases_v2.jsonl`，报告和本次隔离运行 Trace 写入 `eval/reports/`，不修改网页会话或原有结果。

每个案例使用独立 SQLite 和合成结果；规则检查 Trace 完整性、意图、实际执行工具、参数、跨封装查询结果。通过只表示这些自动流程断言通过，最终回答和 PDF 事实准确性仍需人工复核。模型服务或评测执行错误应单独调查，不应被当成回答质量的正常评分。

### Trace 格式

网页每轮使用 `runs/<run_id>/events.jsonl`；新版记录 `trace_id`、`session_id`、`run_id`、`span_id`、`parent_span_id`、步骤开始/结束、耗时及状态。每次模型调用的实际 usage 在 `model_usage` 事件中记录，接口未返回时为 null。`tool_call` 是模型请求；`tool_execution` 是程序真正执行的工具和参数，两者通过 `tool_call_id` 关联。旧日志没有新增字段，不能用旧数据推算不存在的耗时或 token。失败和异常会保留类型；日志不应记录密钥。该 JSONL 是本项目的轻量 Trace，不是 OpenTelemetry 导出格式，评测报告可将 JSONL 转换为 EvalScope 的 AgentTrace 并在样本详情中展示。旧记录未记录的模型原始回复会标明“未记录”；历史 Trace 的 trace_imported 仅表示导入成功，不代表质量评分。

若希望评测真实文档的**已有抽取结果**，可复制修改 `real_case.example.jsonl`，设置 `setup=existing_result`、PDF 绝对路径、厂商和 `run_id`，然后显式指定：

```bash
eval/.venv/bin/python eval/langgraph_eval.py --live --cases-file eval/real_case.example.jsonl --case real_b1
```

该模式仍不重新执行 PDF 抽取；程序会检查 PDF 名称和厂商是否与运行摘要一致，并在单独数据库中运行会话。历史结果可能本身有误，查询到的结果不可自动作为 PDF 金标准。示例依赖对应机器上的文件和历史运行，缺失时需修改案例。自定义文件中的 `id` 必须唯一，且仅使用字母、数字、下划线和横线。


### 查看会话 Trace

在芯片手册助手中选择会话后，点击右上角“查看 Trace”。系统会将该会话最多 100 轮历史记录转换到 EvalScope，并打开对应的样本页；此操作不会调用模型或重新抽取。样本中可以展开模型步骤、工具参数与返回值。报告名“历史对话 Trace（未评分）”，`trace_imported` 只表示导入成功，不是 Agent 正确率。

也可以在服务器上手动导入指定运行：

```bash
cd /root/autodl-tmp/agent
eval/.venv/bin/python eval/langgraph_eval.py --import-runs 运行编号1 运行编号2
./eval/dashboard.sh
```

EvalScope 仪表盘只监听服务器的 `127.0.0.1:19090`。本机启动器会建立 SSH 本地端口转发，在本机访问 `http://127.0.0.1:19090/`。旧版日志中没有采集的中间输出不会被补造。Trace 可能包含用户输入和文档内容，报告仅保存在本机和服务器的用户目录，不要直接上传公开仓库。

会话运行时的工具约束统一由 `tool_policy.py` 检查；`tool_call` 是模型提出的调用，`tool_policy` 记录是否允许及原因，`tool_execution` 表示实际执行，`tool_result` 记录结果。被拦截的调用不会产生对应的执行事件。切换文档由 `session_state.py` 统一处理：同一文档及厂商保留结果，切换时清除最近运行和选中封装；显式指定历史运行可查询，但不会改变当前文档绑定。上述检查只保证调用约束，不证明抽取内容正确。

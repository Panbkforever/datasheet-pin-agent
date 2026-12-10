# Agent 评测集 v1

本目录包含两份用途不同的数据。请勿将模拟流程通过率当作真实模型能力，也不要将 PDF 候选答案当作已经完成的自动评测。

## agent_behavior_v1.jsonl：可供现有 EvalScope 入口使用

22 个案例，覆盖缺文档、跨封装查询、无匹配、多轮追问、普通对话、指定封装查询。`synthetic_two_packages` 为隔离的合成数据：PKG_A 包含 B1/VCC；PKG_B 包含 B1/VCC、B2/GND。每条案例均有独立会话和运行目录，同一案例内多个 turn 共享上下文。`none` 表示没有选择文档。

自动规则检查 trace 结束、意图、工具执行、工具参数和匹配的封装集合；空集合代表工具结果确实返回了空 matches。规则未验证回答是否完整、是否编造引脚名称。匹配工具的精确要求是当前约定，其他合理工具路径可能被误判，需要人工检查。查询前有合成的历史抽取结果；缺文档场景检查不会执行抽取。评测运行器禁止真正执行 PDF 抽取，因此本数据集不能评价抽取流程本身。

运行前准备项目依赖及 eval/requirements.txt；按项目现有配置设置模型。以下命令在项目目录运行：

```bash
cd /root/autodl-tmp/agent
# 无真实模型调用的单案例：仅检查评测链路，不评价 GLM 能力
eval/.venv/bin/python eval/langgraph_eval.py --cases-file eval/datasets/agent_behavior_v1.jsonl --case pin_shared_01
# 真实模型单案例，可能产生费用；每次必须用 --case 指定 ID
eval/.venv/bin/python eval/langgraph_eval.py --live --cases-file eval/datasets/agent_behavior_v1.jsonl --case multiturn_01
```

模拟模型只实现少量固定例子，不支持所有新案例；全量模拟失败不能解释为真实模型失败。真实运行读取配置并调用 GLM，不会执行 PDF 抽取。输出位置和 EvalScope 报告用法参见 `../README.md`。

## pdf_gold_candidate_v1.jsonl：真实手册候选标注

13 条候选，依据现有 `STEF05L_11_9.pdf` 第 3 页 Figure 2 / Table 1 的 PDF 文本整理。`sha256` 用来确认手册版本，页码为 PDF 文件从 1 开始的页序。已按源文档文本核对，仍需人工查看原始页面和标注规则并复核；不能把先前抽取结果作为标准答案。表里的 N.C. 是不适用标记，不能当作该封装的实际引脚。

这份文件的 schema 与 EvalScope 的行为案例不同，**尚未接入自动评分**；后续需建立结果与标准答案的匹配、同义名称规范、缺失/多余项检查，以及人工审核流程。它目前也不构成端到端 PDF 抽取质量评测。仅使用同一份 PDF，覆盖面有限；建议复核后引入更多厂商、封装、复杂页面和独立测试集，再报告准确率。

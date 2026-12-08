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

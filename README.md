# 芯片手册抽取 Agent

模型、API 地址和密钥统一保存在本目录 config.json，文件权限为 600，请勿分享或提交。新安装时从模板创建配置：

    cp config.example.json config.json
    chmod 600 config.json

然后编辑 config.json 填写自己的 API Key。不要提交该文件。

本仓库只包含 Agent 和评测代码。PDF 抽取仍依赖另行准备的 /root/autodl-tmp/extract.py、MinerU 环境及其数据；这些文件没有包含在本仓库中。现有案例中的服务器路径和运行编号需按实际环境调整。

在已配置 MinerU 和项目依赖的环境中运行：

    python /root/autodl-tmp/agent/agent.py '请处理指定PDF并报告结果' --pdf /绝对路径/手册.pdf --vendor TI

如需指定项目环境中的 Python，可设置 EXTRACT_PYTHON 或使用 --python。支持 TI、ST、NEXPERIA、INFINEON、GIGA、ELAN、ABOV。--pdf 和 --vendor 必须明确指定。支持查询已有结果中的封装和引脚，封装名按原始结果精确匹配。

Agent 显式开启 --semantic-classify，相关调用可能产生费用。每次运行在 runs 下创建独立目录，并记录任务、工具调用、结果和日志。JSON 可读取不代表抽取内容准确。项目约定不得自行批量运行或调用付费模型验证。

## 当前功能

- 接受相对或绝对 PDF 路径，运行前检查文件和厂商参数。
- 开始抽取时显示日志位置，报告摘要中的封装数和引脚数。
- 区分 PyTorch GPU 清理提示和其他警告，详细内容见 extract.log。
- 每次任务最多执行一次抽取，避免模型重复调用；模型返回失败时保留已生成文件和日志。
- 摘要和警告只用于说明执行情况，并非 PDF 内容准确性验证。

## 查询引脚

可用自然语言列出已有抽取结果，或查询某个结果的封装和引脚；查询不重新解析 PDF，但调用 GLM 可能计费。每页最多返回 50 条，支持分页。示例：

    python agent/agent.py "查询 L9177A-QFP_65 结果中封装 a 的 DIR 引脚"

封装名称来自原始结果，不自动推断别名或验证正确性。

## 代码结构

- agent.py：命令行入口、任务与工具调度。
- model_client.py：GLM API 调用。
- extract_tools.py：调用现有项目抽取单个 PDF。
- query_tools.py：查询已有结果、封装与引脚。
- config.json：模型连接配置和密钥；请勿提交或分享。
- runs/：运行日志和输出结果。

## Agent 评测

单案例评测工具与说明位于 agent/eval/README.md，可离线评分既有日志；调用新案例可能产生费用。

## LangGraph 运行架构

Agent 使用独立的 Python 3.11 环境 agent/.venv，LangGraph 负责模型与工具节点之间的调度；PDF 抽取默认继续使用 MinerU/.venv/bin/python。直接执行原有的 python agent/agent.py 命令时，入口会自动切换到 Agent 环境。可通过 EXTRACT_PYTHON 或 --python 指定抽取环境。GLM 配置、语义分类、运行记录及查询结果沿用原来的格式。

主要新增模块 graph_runner.py 定义图状态、模型节点、工具节点及路由。模型使用仍由 model_client.py 负责。

## 多轮对话

在项目目录加载原项目所需的环境变量，启动交互式会话：

    cd /root/autodl-tmp
    source .env
    source MinerU/.venv/bin/activate
    python agent/chat.py

程序会显示会话 ID。可以直接输入“请提取 /root/autodl-tmp/pdf_ST/文件.pdf，厂商 ST”；模型有时需要追问。也可用明确命令设置当前文档：

    /use "/root/autodl-tmp/pdf_ST/文件.pdf" ST

然后输入“请提取当前文件”，或者在已有结果后追问“查询 DIR 引脚”。/status 查看当前文件、厂商、结果编号和封装；/exit 保存并退出。

下次恢复同一会话：

    python agent/chat.py --session 会话ID

每个用户轮次会调用 GLM，抽取还启用语义分类，可能收费。仅明确提出抽取时才允许调用抽取工具；查询不应重复抽取。当前会话保存至 sessions/checkpoints.sqlite，目录和数据库限制为当前用户访问，不上传 GitHub。模型调用的上下文保留最近 10 个完整用户轮次；SQLite 检查点与日志仍会保存历史，需自行管理存储。不同会话使用不同 ID，切换 PDF 或厂商清空旧结果绑定。会话中途出错时不会自动重试，需检查日志并新建会话，以避免重复抽取。原来的单次 agent.py 接口不变。

## 网页界面

网页界面可创建、恢复、重命名和删除会话，选择服务器上的 PDF 与厂商，并与 Agent 进行多轮对话。删除会话会移除对话和上下文且无法恢复，但不会删除已有的抽取文件与运行日志。网页与命令行使用同一套 LangGraph 会话状态。模型回复和抽取调用可能产生费用。

在服务器启动服务：

    cd /root/autodl-tmp
    set -a
    source .env
    set +a
    agent/.venv/bin/python agent/web/server.py

服务仅监听服务器的 127.0.0.1:8765，不直接对公网开放。远程使用时需在自己的电脑建立 SSH 端口转发，将本机端口转到服务器的 127.0.0.1:8765，再用浏览器打开本机地址。不要将服务绑定到公网；界面能访问服务器文件并调用付费模型。

web/server.py 使用标准库 HTTP 服务，web/index.html、style.css 和 app.js 是前端文件。服务进程停止或端口转发断开时，页面不可用，已有会话仍保存在 sessions/。


### 多轮任务处理

每轮先由配置的模型输出任务类型及可能的引脚、封装参数，再检查必要条件，随后进入工具调用与结果检查。模型理解仅供路由参考；抽取仍需本轮明确请求并通过文档、厂商和重复执行检查。意图解析失败时回退到原有对话流程，不自动授权抽取。

查询引脚未指定封装时，可以查询当前记录的所有封装；多个匹配应分别展示。工具检查记录状态、来源、警告和是否经过准确性核验，不会对照原 PDF 验证抽取内容。每轮会额外进行一次模型意图分析，可能增加少量耗时和费用；可在对应运行目录的 `events.jsonl` 中查看 `task_intent`、`preflight` 和 `tool_check` 事件。

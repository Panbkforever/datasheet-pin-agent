"""LangGraph 编排：模型决策、受控工具执行与结束。"""
import json
from pathlib import Path
import sys
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    messages: list[dict[str, Any]]
    model_steps: int
    last_message: dict[str, Any]
    extraction_result: Any
    answer: str


def build_agent_graph(*, model, key, base_url, tools, model_call, record, trace,
                      runs_dir, run_dir, python, approved_pdf, approved_vendor,
                      extract_single_pdf, list_extractions, find_package_pins):
    """每个任务创建图，工具只访问用户显式授权的输入。"""

    def model_node(state: AgentState):
        if state["model_steps"] >= 8:
            record(trace, "error", message="超过最大工具调用轮数")
            raise RuntimeError("超过最大工具调用轮数")
        try:
            response = model_call(state["messages"], model, key, base_url, tools)
            message = response["choices"][0]["message"]
        except (RuntimeError, KeyError, IndexError, ValueError) as exc:
            record(trace, "error", message=str(exc))
            print("运行记录保存在:", run_dir, file=sys.stderr)
            if state["extraction_result"] is not None:
                print("抽取结果已保存在:", run_dir, file=sys.stderr)
                print(json.dumps(state["extraction_result"], ensure_ascii=False, indent=2), file=sys.stderr)
            raise
        messages = [*state["messages"], message]
        result = {"messages": messages, "last_message": message,
                  "model_steps": state["model_steps"] + 1}
        if not message.get("tool_calls"):
            answer = message.get("content") or ""
            record(trace, "final", answer=answer, usage=response.get("usage"))
            result["answer"] = answer
        return result

    def tool_node(state: AgentState):
        messages = list(state["messages"])
        extraction_result = state["extraction_result"]
        for call in state["last_message"].get("tool_calls") or []:
            name = call.get("function", {}).get("name")
            try:
                args = json.loads(call.get("function", {}).get("arguments", "{}"))
                if name not in ("extract_single_pdf", "list_extractions", "find_package_pins") or not isinstance(args, dict):
                    raise ValueError("未知工具或无效参数")
                record(trace, "tool_call", tool=name, arguments=args)
                if name == "list_extractions":
                    result = list_extractions(runs_dir)
                elif name == "find_package_pins":
                    result = find_package_pins(runs_dir, args.get("run_id"), args.get("package"),
                                               args.get("pin"), args.get("offset", 0))
                elif not approved_pdf or not approved_vendor:
                    result = {"status": "error", "message": "执行抽取必须通过 --pdf 和 --vendor 指定文件及厂商。"}
                elif (Path(args.get("pdf_path", "")).expanduser().resolve() != Path(approved_pdf).expanduser().resolve()
                      or str(args.get("vendor", "")).upper() != approved_vendor.upper()):
                    result = {"status": "error", "message": "模型参数与用户指定的参数不一致，已拒绝。"}
                elif extraction_result is not None:
                    result = {"status": "already_run", "message": "本次任务已执行，禁止重复抽取。",
                              "previous_result": extraction_result}
                else:
                    result = extract_single_pdf(args, run_dir, python)
                    extraction_result = result
            except (ValueError, TypeError, OSError) as exc:
                result = {"status": "error", "message": str(exc)}
            record(trace, "tool_result", tool=name, result=result)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
        return {"messages": messages, "extraction_result": extraction_result}

    def route(state: AgentState):
        return "tools" if state["last_message"].get("tool_calls") else END

    graph = StateGraph(AgentState)
    graph.add_node("model", model_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", route, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()

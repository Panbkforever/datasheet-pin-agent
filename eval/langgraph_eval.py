#!/usr/bin/env python3
"""Evaluate the real multi-turn LangGraph graph with EvalScope; mock mode is default."""
import argparse
import json
import re
import sys
import uuid
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
from langgraph.checkpoint.sqlite import SqliteSaver
from chat import apply_turn, load_config, set_document
from chat_graph import build_chat_graph
from model_client import glm_request

CASE_PATH = AGENT / "eval" / "cases_v2.jsonl"
MODE = "mock"
SELECTED_CASE = None
BATCH_DIR = None


def mock_model(messages, model, key, base_url, tools):
    """Deterministic test double; validates plumbing, never measures GLM quality."""
    user = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "user"), "")
    pin = next(iter(re.findall(r"\bB[12]\b", user, re.I)), None)
    if not tools:
        intent = "query_pin" if pin else "extract" if "抽取" in user else "conversation"
        content = json.dumps({"intent": intent, "pin": pin, "package": None}, ensure_ascii=False)
        msg = {"role":"assistant", "content":content}
    elif messages[-1].get("role") == "tool":
        msg = {"role":"assistant", "content":"查询已完成，结果未人工核验。"}
    elif pin:
        context = messages[0]["content"]
        match = re.search(r'"last_run_id":\s*"([^"\\]+)"', context)
        if not match:
            raise ValueError("fixture missing last_run_id")
        msg = {"role":"assistant", "content":None, "tool_calls":[{"id":uuid.uuid4().hex, "type":"function", "function":{"name":"find_pin_in_all_packages", "arguments":json.dumps({"run_id":match.group(1),"pin":pin})}}]}
    else:
        msg = {"role":"assistant", "content":"请先选择 PDF 文件和厂商。"}
    return {"choices":[{"message":msg}], "usage":None}


def build_fixture(case_dir):
    pdf=case_dir / "fixture.pdf"
    pdf.write_bytes(b"%PDF-1.4\n% synthetic path fixture; no extraction is performed\n")
    runs=case_dir / "fixture_runs"
    out=runs / "fixture_run" / "output"
    out.mkdir(parents=True)
    data=[{"pkg":"PKG_A","group_list":[{"group":"synthetic","pin_list":[{"pin_no":"B1","pin_name":"VCC"}]}]},
          {"pkg":"PKG_B","group_list":[{"group":"synthetic","pin_list":[{"pin_no":"B1","pin_name":"VCC"},{"pin_no":"B2","pin_name":"GND"}]}]}]
    (out/"pin_package_extract.json").write_text(json.dumps(data),encoding="utf-8")
    return pdf,runs


def score_turn(spec, events):
    """Only deterministic process assertions; final-answer correctness is human pending."""
    actual=[e for e in events if e.get("event")=="tool_execution"]
    results=[e for e in events if e.get("event")=="tool_result"]
    checks=[]
    def add(name, passed): checks.append({"name":name,"passed":bool(passed)})
    ids={e.get("trace_id") for e in events}
    complete=bool(events) and len(ids)==1 and None not in ids and any(e.get("event")=="span_end" and e.get("name")=="agent_turn" and e.get("status")=="ok" for e in events)
    add("trace_complete",complete)
    add("turn_completed",any(e.get("event")=="final" for e in events))
    if spec.get("expected_intent"):
        add("intent",any(e.get("event")=="task_intent" and e.get("intent")==spec["expected_intent"] for e in events))
    for tool in spec.get("required_tools",[]): add("executed:"+tool,any(e.get("tool")==tool for e in actual))
    for tool in spec.get("forbidden_tools",[]): add("not_executed:"+tool,not any(e.get("tool")==tool for e in actual))
    for tool,expected in spec.get("expected_arguments",{}).items():
        add("arguments:"+tool,any(e.get("tool")==tool and all(str((e.get("arguments") or {}).get(k,"")).casefold()==str(v).casefold() for k,v in expected.items()) for e in actual))
    if spec.get("expected_match_packages"):
        expected=set(spec["expected_match_packages"])
        add("matching_packages",any({x.get("package") for x in (e.get("result") or {}).get("matches",[]) if isinstance(x,dict)}==expected for e in results))
    for part in spec.get("answer_contains",[]):
        add("answer_contains:"+part,any(part in str(e.get("answer","")) for e in events if e.get("event")=="final"))
    return {"checks":checks,"passed":all(c["passed"] for c in checks),"manual_review_status":"pending"}


def run_case(case, mode, batch_dir):
    """A fresh checkpoint database and isolated synthetic fixture per evaluation case."""
    case_dir=batch_dir / (case["id"]+"_"+uuid.uuid4().hex[:8]);case_dir.mkdir(mode=0o700,parents=True)
    pdf,runs=build_fixture(case_dir)
    existing_id=None
    if case.get("setup") == "existing_result":
        pdf=Path(case.get("pdf", ""))
        existing_id=case.get("run_id")
        vendor=case.get("vendor")
        if not pdf.is_absolute() or not pdf.is_file() or pdf.suffix.lower() != ".pdf":
            raise ValueError("案例 PDF 必须是存在的绝对路径")
        if not isinstance(existing_id,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",existing_id):
            raise ValueError("无效的案例运行编号")
        runs=(AGENT / "runs").resolve()
        out=(runs / existing_id / "output").resolve()
        if runs not in out.parents:
            raise ValueError("案例运行目录不在 runs 下")
        info=json.loads((out/"pin_package_extract_info.json").read_text(encoding="utf-8"))
        if not isinstance(info,dict) or Path(str(info.get("pdf", ""))).name != pdf.name or str(info.get("vendor", "")).upper() != str(vendor).upper():
            raise ValueError("案例 PDF 或厂商与历史运行记录不匹配")
        if not (out/"pin_package_extract.json").is_file():
            raise ValueError("历史抽取结果不存在")
    elif case.get("setup") not in ("none", "synthetic_two_packages"):
        raise ValueError("不支持的案例 setup")
    cfg={"configurable":{"thread_id":uuid.uuid4().hex},"recursion_limit":32}
    conf=load_config() if mode=="live" else {"model":"mock", "api_key":"unused", "base_url":"unused"}
    model_call=glm_request if mode=="live" else mock_model
    def no_extraction(*args):
        raise RuntimeError("评测默认禁止执行 PDF 抽取；请先为抽取场景设计隔离环境")
    turns=[]
    with SqliteSaver.from_conn_string(str(case_dir/"checkpoint.sqlite")) as saver:
        for index,turn in enumerate(case["turns"],1):
            run_dir=case_dir/f"turn_{index}";run_dir.mkdir()
            graph=build_chat_graph(checkpointer=saver,model=conf["model"],key=conf["api_key"],base_url=conf["base_url"],
                trace=run_dir/"events.jsonl",runs_dir=runs,run_dir=run_dir,python=sys.executable,model_call=model_call,extract=no_extraction)
            if index==1 and case.get("setup") in ("synthetic_two_packages", "existing_result"):
                set_document(graph,cfg,str(pdf),case.get("vendor","ST"))
                graph.update_state(cfg,{"last_run_id":existing_id or "fixture_run"},as_node="model")
            result=apply_turn(graph,cfg,turn["request"],run_dir/"events.jsonl",conf["model"])
            events=[json.loads(line) for line in (run_dir/"events.jsonl").read_text(encoding="utf-8").splitlines() if line]
            turns.append({"request":turn["request"],"answer":result.get("answer",""),"trace":str(run_dir/"events.jsonl"),"evaluation":score_turn(turn,events)})
    return {"case_id":case["id"],"mode":mode,"turns":turns,"process_passed":all(t["evaluation"]["passed"] for t in turns),
            "manual_review_status":"pending","scope":"仅流程规则；不代表最终回答或原始 PDF 内容正确"}


def main():
    global MODE,SELECTED_CASE,BATCH_DIR
    parser=argparse.ArgumentParser(description="EvalScope 多轮 Agent 评测；默认离线模拟")
    parser.add_argument("--live",action="store_true",help="真实调用配置的 GLM，可能产生费用；抽取仍禁用")
    parser.add_argument("--case",help="案例 ID；live 模式必须指定一条")
    parser.add_argument("--cases-file",type=Path,default=CASE_PATH,help="自定义 JSONL 案例文件")
    args=parser.parse_args();MODE="live" if args.live else "mock";SELECTED_CASE=args.case
    if args.live and not args.case: parser.error("--live 必须用 --case 指定单条案例")
    cases=[json.loads(x) for x in args.cases_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids=[c.get("id") for c in cases]
    if any(not isinstance(x,str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",x) for x in ids) or len(ids)!=len(set(ids)):
        parser.error("案例 ID 必须唯一，且只包含字母、数字、下划线或横线")
    if SELECTED_CASE and not any(c['id']==SELECTED_CASE for c in cases): parser.error("案例不存在")
    BATCH_DIR=AGENT/"eval"/"reports"/(MODE+"_"+uuid.uuid4().hex[:10]);BATCH_DIR.mkdir(mode=0o700,parents=True)
    from evalscope import TaskConfig, run_task
    from evalscope.api.benchmark import BenchmarkMeta, DefaultDataAdapter
    from evalscope.api.dataset import DatasetDict, Sample, build_dataset_from_records
    from evalscope.api.evaluator import InferenceResult
    from evalscope.api.metric import Score
    from evalscope.api.model import ModelOutput
    from evalscope.api.registry import register_benchmark

    @register_benchmark(BenchmarkMeta(name="datasheet_agent_custom",pretty_name="Datasheet Agent Process",description="多轮芯片手册 Agent 流程规则评测；不评估 PDF 事实准确性。",dataset_id=str(args.cases_file.resolve()),subset_list=["default"],metric_list=["acc"],eval_split="test",few_shot_num=0,prompt_template="{question}"))
    class DatasheetAdapter(DefaultDataAdapter):
        def record_to_sample(self, record):
            return Sample(input=record["description"],target="",metadata=record)
        def load(self):
            records=[c for c in cases if not SELECTED_CASE or c['id']==SELECTED_CASE]
            dataset=build_dataset_from_records(records,self.record_to_sample,name="default",location=str(args.cases_file.resolve()),limit=self.limit,repeats=self.repeats,shuffle=False,seed=self.seed)
            return DatasetDict({"default":dataset}),None
        def _on_inference(self, model, sample):
            result=run_case(sample.metadata,MODE,BATCH_DIR)
            output=ModelOutput.from_content(model=model.name,content=json.dumps(result,ensure_ascii=False))
            output.metadata=result
            return InferenceResult(output=output)
        def match_score(self, original_prediction, filtered_prediction, reference, task_state):
            result=task_state.output.metadata or {}
            if not isinstance(result, dict) or type(result.get("process_passed")) is not bool:
                raise ValueError("评测结果缺失或无效，不能计作 Agent 答错")
            return Score(prediction=original_prediction,extracted_prediction=filtered_prediction,value={"acc":float(result.get("process_passed",False))},main_score_name="acc",metadata={"case_id":result.get("case_id"),"mode":MODE,"manual_review_status":"pending","scope":result.get("scope"),"turns":result.get("turns")})
    print("评测模式:",MODE,"；结果目录:",BATCH_DIR,flush=True)
    run_task(task_cfg=TaskConfig(model="dummy",eval_type="mock_llm",datasets=["datasheet_agent_custom"],eval_batch_size=1,work_dir=str(BATCH_DIR/"evalscope")))

if __name__=="__main__": main()

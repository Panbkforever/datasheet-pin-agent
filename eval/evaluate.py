#!/usr/bin/env python3
"""Score a single existing agent trace or explicitly run one case."""
import argparse
import datetime
import json
from pathlib import Path
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
AGENT = HERE.parent

def load_cases(path=HERE / "cases.jsonl"):
    cases = {}
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        case = json.loads(line)
        key = case["id"]
        if key in cases:
            raise ValueError("重复案例 ID: " + key)
        cases[key] = case
    return cases

def read_trace(path):
    events = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("日志第 %d 行不是对象" % line_no)
            events.append(event)
    return events

def score(case, events):
    checks = []
    def check(name, ok, detail):
        checks.append({"name": name, "passed": bool(ok), "detail": detail})
    calls = [e for e in events if e.get("event") == "tool_call"]
    results = [e for e in events if e.get("event") == "tool_result"]
    names = [e.get("tool") for e in calls]
    check("运行结束", any(e.get("event") == "final" for e in events),
          "日志必须包含 final 事件，运行中断不能视为通过")
    for tool in case.get("required_tools", []):
        check("调用 " + tool, tool in names, "实际工具: " + ", ".join(str(n) for n in names))
    allowed = case.get("allowed_tools", [])
    unexpected = [n for n in names if n not in allowed]
    check("无额外工具调用", not unexpected, "非预期工具: " + str(unexpected))
    for tool, expected in case.get("expected_arguments", {}).items():
        matching = [e for e in calls if e.get("tool") == tool and isinstance(e.get("arguments"), dict)
                    and all(str(e["arguments"].get(k, "")).casefold() == str(v).casefold()
                            for k,v in expected.items())]
        check(tool + " 参数", bool(matching), "期望: " + json.dumps(expected, ensure_ascii=False))
    for tool, expected in case.get("expected_results", {}).items():
        matching = [e for e in results if e.get("tool") == tool and isinstance(e.get("result"), dict)
                    and all(e["result"].get(k) == v for k,v in expected.items())]
        check(tool + " 结果", bool(matching), "期望: " + json.dumps(expected, ensure_ascii=False))
    if "expected_pin" in case:
        expected=case["expected_pin"]
        match=any(all(str(pin.get(k,"")).casefold()==str(v).casefold() for k,v in expected.items())
                  for e in results if e.get("tool")=="find_package_pins"
                  for pin in (e.get("result",{}).get("pins",[]) if isinstance(e.get("result"),dict) else [])
                  if isinstance(pin,dict))
        check("查询引脚",match,"期望: "+json.dumps(expected,ensure_ascii=False))
    return {"case_id":case["id"], "description":case["description"],
            "automated_status":"passed" if all(c["passed"] for c in checks) else "failed",
            "checks":checks, "manual_review_status":"pending",
            "manual_review":case.get("manual_review", ""),
            "scope":"规则检查工具调用和工具返回，不等于最终回答或引脚事实正确。"}

def run_case(case, project_python):
    command=[project_python,str(AGENT/"agent.py"),case["request"]]
    if case.get("pdf"):
        command.extend(["--pdf",case["pdf"],"--vendor",case["vendor"]])
    before={p.name for p in (AGENT/"runs").iterdir()} if (AGENT/"runs").exists() else set()
    try:
        p=subprocess.run(command,cwd=AGENT.parent,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=3900)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Agent 超时；请检查 agent/runs 下生成的日志") from exc
    # 入口只报告其自身的目录；不通过目录时间推断，避免并发混淆。
    marker="运行记录:"
    matches=[line.split(marker,1)[1].strip() for line in p.stdout.splitlines() if marker in line]
    if len(matches)!=1:
        raise RuntimeError("Agent 未正常报告运行目录（退出码 %s）；请检查输出和 agent/runs" % p.returncode)
    run_dir=Path(matches[0]).resolve()
    runs=(AGENT/"runs").resolve()
    if run_dir.parent != runs or run_dir.name in before or not (run_dir/"events.jsonl").is_file():
        raise RuntimeError("Agent 返回的运行目录无效或不是本次运行")
    return run_dir/"events.jsonl",p.returncode

def main():
    p=argparse.ArgumentParser(description="Agent 单案例评测；默认只读取已有运行日志")
    p.add_argument("--list",action="store_true",help="列出案例，不调用模型")
    p.add_argument("--case",help="案例 ID")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--trace",type=Path,help="已有运行的 events.jsonl")
    group.add_argument("--run",action="store_true",help="显式执行一条案例，会调用模型，可能产生费用")
    p.add_argument("--python",default=sys.executable,help="执行 Agent 的 Python 环境")
    p.add_argument("--output",type=Path,help="可选，指定报告输出文件；默认只打印")
    args=p.parse_args()
    try:
        cases=load_cases()
        if args.list:
            for c in cases.values(): print(c["id"]+"\t"+c["description"])
            return 0
        if not args.case or args.case not in cases:
            p.error("请使用 --case 指定有效案例，先用 --list 查看")
        if not args.trace and not args.run:
            p.error("请选择 --trace 或 --run")
        case=cases[args.case]
        trace,rc=(run_case(case,args.python) if args.run else (args.trace,None))
        report=score(case,read_trace(trace))
        report.update({"trace":str(trace),"agent_exit_code":rc,
                       "evaluated_at":datetime.datetime.now(datetime.timezone.utc).isoformat()})
        if rc is not None and rc!=0:
            report["automated_status"]="failed"
            report["checks"].append({"name":"Agent退出码","passed":False,"detail":str(rc)})
        formatted=json.dumps(report,ensure_ascii=False,indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(formatted+"\n",encoding="utf-8")
        print(formatted)
        return 0 if report["automated_status"]=="passed" else 1
    except (OSError,ValueError,KeyError,RuntimeError,json.JSONDecodeError) as exc:
        print("评测未完成: "+str(exc),file=sys.stderr)
        return 2

if __name__=="__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""命令行多轮会话：SQLite + LangGraph。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import sys
import uuid
import datetime

HOME = Path(__file__).resolve().parent
agent_python = HOME / ".venv" / "bin" / "python"
if __name__ == "__main__" and agent_python.is_file() and Path(sys.executable).resolve() != agent_python.resolve():
    os.execv(str(agent_python), [str(agent_python), str(Path(__file__).resolve()), *sys.argv[1:]])

from langgraph.checkpoint.sqlite import SqliteSaver
from agent import ROOT, record
from trace_utils import trace_context, span
from chat_graph import build_chat_graph, context_from_input, recent_messages


def init_run():
    run_id=datetime.datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    run_dir=HOME/"runs"/run_id
    run_dir.mkdir(parents=True)
    return run_dir


def load_config():
    conf=json.loads((HOME/"config.json").read_text(encoding="utf-8"))
    if not all(isinstance(conf.get(k),str) and conf[k].strip() for k in ("model","base_url","api_key")):
        raise ValueError("config.json 需要 model、base_url 和 api_key")
    return conf


def make_graph(saver,conf,run_dir,python,model_call=None,extract=None):
    params=dict(checkpointer=saver,model=conf["model"],key=conf["api_key"],base_url=conf["base_url"],
                trace=run_dir/"events.jsonl",runs_dir=HOME/"runs",run_dir=run_dir,python=python)
    if model_call: params["model_call"]=model_call
    if extract: params["extract"]=extract
    return build_chat_graph(**params)


def apply_turn(graph,config,text,trace,model):
    snapshot=graph.get_state(config)
    if snapshot.next:
        raise RuntimeError("上次执行中断，当前会话不自动重试，避免重复抽取；请检查运行日志并新建会话。")
    prev=snapshot.values or {}
    messages=recent_messages([*prev.get("messages",[]),{"role":"user","content":text}])
    session_id=config["configurable"]["thread_id"]
    with trace_context(uuid.uuid4().hex, session_id, trace.parent.name):
        with span(record, trace, "agent_turn"):
            record(trace,"start",model=model,request=text,thread_id=session_id,trace_schema_version=1)
            try:
                result=graph.invoke({"messages":messages,"latest_user":text,"steps":0,
                                     "last_message":{},"extraction_result":None,"answer":"", "task_intent":{},
                                     "tool_results":[], "tool_check":{}},config)
            except Exception as exc:
                record(trace,"error",message=type(exc).__name__)
                raise
            return result


def set_document(graph,config,path,vendor):
    snapshot=graph.get_state(config)
    if snapshot.next: raise RuntimeError("上次执行中断；请检查日志并新建会话。")
    # /use 提供明确的用户输入；不得自行推断。
    doc,error=context_from_input(path+" "+vendor,path,vendor)
    if error: raise ValueError(error)
    prev=snapshot.values or {}
    if doc["current_pdf"]==prev.get("current_pdf") and doc["vendor"]==prev.get("vendor"):
        doc["last_run_id"]=prev.get("last_run_id")
        doc["selected_package"]=prev.get("selected_package")
    graph.update_state(config,doc,as_node="model")
    return doc


def status(graph,config):
    snapshot=graph.get_state(config)
    state=snapshot.values or {}
    return {k:state.get(k) for k in ("current_pdf","vendor","last_run_id","selected_package")}


def main():
    parser=argparse.ArgumentParser(description="芯片手册 Agent 多轮对话")
    parser.add_argument("--session",help="恢复已有会话 ID；不指定则创建新会话")
    parser.add_argument("--python",default=os.environ.get("EXTRACT_PYTHON",str(ROOT/"MinerU"/".venv"/"bin"/"python")),help="PDF 抽取所使用的 Python")
    args=parser.parse_args()
    session=args.session or uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",session):
        parser.error("会话 ID 只能包含字母、数字、下划线和横线")
    try: conf=load_config()
    except (OSError,ValueError,json.JSONDecodeError) as exc:
        print("配置错误:",exc,file=sys.stderr);return 1
    directory=HOME/"sessions"
    directory.mkdir(mode=0o700,exist_ok=True)
    os.chmod(directory,0o700)
    lockpath=directory/(session+".lock")
    with lockpath.open("a") as lock:
        os.chmod(lockpath,0o600)
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("该会话正在其他进程中使用。",file=sys.stderr);return 1
        db=directory/"checkpoints.sqlite"
        with SqliteSaver.from_conn_string(str(db)) as saver:
            os.chmod(db,0o600)
            config={"configurable":{"thread_id":session},"recursion_limit":32}
            # 仅检查状态，不创建运行目录或调用模型。
            probe=build_chat_graph(checkpointer=saver,model=conf["model"],key=conf["api_key"],
                 base_url=conf["base_url"],trace=directory/"unused",runs_dir=HOME/"runs",
                 run_dir=HOME/"runs"/"unused",python=args.python)
            snap=probe.get_state(config)
            if args.session and not snap.values:
                print("没有找到该会话，请检查 ID；不指定 --session 可新建。",file=sys.stderr);return 1
            if not snap.values:
                probe.update_state(config, {"messages": [], "current_pdf": None, "vendor": None,
                                           "last_run_id": None, "selected_package": None},
                                   as_node="model")
                snap=probe.get_state(config)
            print("会话 ID:",session)
            print("输入消息开始对话。/status 查看状态，/use 路径 厂商 切换文档，/exit 退出。")
            if snap.next:
                print("该会话上次执行中断，请先检查日志；为避免重复执行，请新建会话。",file=sys.stderr)
                return 1
            while True:
                try: text=input("\n你：").strip()
                except (EOFError,KeyboardInterrupt):
                    print("\n会话已保存。");break
                if not text: continue
                if text=="/exit":
                    print("会话已保存。");break
                if text=="/status":
                    print(json.dumps(status(probe,config),ensure_ascii=False,indent=2));continue
                if text.startswith("/use "):
                    try:
                        parts=shlex.split(text)
                        if len(parts)!=3: raise ValueError('用法：/use "PDF路径" ST')
                        print("已设置:",json.dumps(set_document(probe,config,parts[1],parts[2]),ensure_ascii=False))
                    except ValueError as exc: print("设置失败:",exc)
                    continue
                run_dir=init_run()
                graph=make_graph(saver,conf,run_dir,args.python)
                try:
                    result=apply_turn(graph,config,text,run_dir/"events.jsonl",conf["model"])
                    print("\nAgent：",result.get("answer",""))
                    print("本轮记录:",run_dir)
                except (RuntimeError,KeyError,IndexError,ValueError,OSError) as exc:
                    print("执行失败:",exc,file=sys.stderr)
                    print("本轮记录:",run_dir,file=sys.stderr)
                    print("为避免重复执行，已停止会话；请检查日志。",file=sys.stderr)
                    return 1
    return 0

if __name__=="__main__": sys.exit(main())

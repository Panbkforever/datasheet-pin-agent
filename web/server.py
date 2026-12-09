#!/usr/bin/env python3
"""Loopback-only web interface for the PDF agent."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HOME = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HOME))
from langgraph.checkpoint.sqlite import SqliteSaver
from chat import apply_turn, init_run, load_config, make_graph, set_document, status
from extract_tools import ROOT, VENDORS

WEB = Path(__file__).resolve().parent
SESSIONS = HOME / "sessions"
DB = SESSIONS / "checkpoints.sqlite"
RUNS = HOME / "runs"
JOBS = {}
JOBS_LOCK = threading.Lock()
TOKEN = secrets.token_urlsafe(32)
EXTRACT_PYTHON = os.environ.get("EXTRACT_PYTHON", str(ROOT / "MinerU" / ".venv" / "bin" / "python"))


def session_config(sid):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", sid or ""):
        raise ValueError("无效的会话编号")
    return {"configurable": {"thread_id": sid}, "recursion_limit": 32}


def setup_db():
    SESSIONS.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(SESSIONS, 0o700)
    with SqliteSaver.from_conn_string(str(DB)) as saver:
        saver.setup()
    with sqlite3.connect(str(DB)) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS web_session_titles (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)")
    os.chmod(DB, 0o600)


def lock_session(sid):
    session_config(sid)
    lock = (SESSIONS / (sid + ".lock")).open("a")
    os.chmod(lock.name, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError("此会话正在运行，请等待完成")
    return lock


def graph_for(saver, run_dir):
    return make_graph(saver, load_config(), run_dir, EXTRACT_PYTHON)


def probe(saver):
    return graph_for(saver, HOME / "runs" / "unused")


def display_messages(items):
    """Expose progress and extraction warnings without changing stored conversation state."""
    messages = []
    extraction_calls = set()
    for item in items:
        role = item.get("role")
        content = item.get("content")
        if role == "assistant":
            calls = item.get("tool_calls") or []
            for call in calls:
                if call.get("function", {}).get("name") == "extract_single_pdf":
                    extraction_calls.add(call.get("id"))
            if isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content, "kind": "progress" if calls else "answer"})
        elif role == "user" and isinstance(content, str) and content.strip():
            messages.append({"role": role, "content": content})
        elif role == "tool" and item.get("tool_call_id") in extraction_calls:
            try:
                result = json.loads(content)
            except (TypeError, ValueError):
                continue
            warnings = result.get("warnings", []) if isinstance(result, dict) else []
            if not isinstance(warnings, list):
                continue
            for warning in warnings:
                message = warning.get("message") if isinstance(warning, dict) else None
                if isinstance(message, str) and message.strip():
                    messages.append({"role": "assistant", "kind": "warning", "content": message[:500]})
    return messages


def snapshot(sid):
    config = session_config(sid)
    with SqliteSaver.from_conn_string(str(DB)) as saver:
        graph = probe(saver)
        snap = graph.get_state(config)
        if not snap.values:
            raise KeyError("会话不存在")
        state = snap.values
        messages = display_messages(state.get("messages", []))
        with sqlite3.connect(str(DB)) as connection:
            custom = connection.execute("SELECT title FROM web_session_titles WHERE thread_id = ?", (sid,)).fetchone()
        first = next((m["content"] for m in messages if m["role"] == "user"), "")
        doc = state.get("current_pdf")
        title = custom[0] if custom else first[:36] or (Path(doc).name if doc else "新会话")
        return {"id": sid, "title": title, "messages": messages, "interrupted": bool(snap.next),
                "context": {k: state.get(k) for k in ("current_pdf", "vendor", "last_run_id", "selected_package")}}


def list_sessions():
    with sqlite3.connect(str(DB)) as connection:
        rows = connection.execute("SELECT thread_id, MAX(rowid) AS last_row FROM checkpoints WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY last_row DESC LIMIT 100").fetchall()
    result = []
    for sid, _ in rows:
        try:
            data = snapshot(sid)
            data.pop("messages")
            result.append(data)
        except (KeyError, ValueError, OSError):
            continue
    return result


def create_session():
    sid = uuid.uuid4().hex
    config = session_config(sid)
    with SqliteSaver.from_conn_string(str(DB)) as saver:
        graph = probe(saver)
        graph.update_state(config, {"messages": [], "current_pdf": None, "vendor": None,
                                    "last_run_id": None, "selected_package": None}, as_node="model")
    return sid



def rename_session(sid, title):
    session_config(sid)
    if not isinstance(title, str):
        raise ValueError("请输入会话名称")
    title = title.strip()
    if not title or len(title) > 80 or any(ord(ch) < 32 for ch in title):
        raise ValueError("会话名称须为 1 至 80 个字符，且不能包含换行")
    lock = lock_session(sid)
    try:
        snapshot(sid)
        with sqlite3.connect(str(DB)) as connection:
            connection.execute("INSERT INTO web_session_titles(thread_id,title) VALUES (?,?) ON CONFLICT(thread_id) DO UPDATE SET title=excluded.title", (sid, title))
        return title
    finally:
        lock.close()


def delete_session(sid):
    session_config(sid)
    lock = lock_session(sid)
    try:
        snapshot(sid)
        with SqliteSaver.from_conn_string(str(DB)) as saver:
            saver.delete_thread(sid)
        with sqlite3.connect(str(DB)) as connection:
            connection.execute("DELETE FROM web_session_titles WHERE thread_id = ?", (sid,))
    finally:
        lock.close()


def export_session_traces(sid):
    """Convert this session's existing turns without rerunning the agent or model."""
    session_config(sid)
    lock = lock_session(sid)
    try:
        snapshot(sid)
        runs = []
        if RUNS.is_dir():
            for folder in sorted(RUNS.iterdir()):
                if not folder.is_dir() or folder.is_symlink() or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}",folder.name):
                    continue
                event_file = folder / "events.jsonl"
                if not event_file.is_file(): continue
                try:
                    with event_file.open(encoding="utf-8") as stream:
                        for line in stream:
                            item = json.loads(line)
                            if item.get("event") == "start":
                                if item.get("session_id", item.get("thread_id")) == sid:
                                    runs.append(folder.name)
                                break
                except (OSError, ValueError, TypeError):
                    continue
        if not runs: raise ValueError("当前会话还没有可查看的 Trace。")
        if len(runs) > 100: raise ValueError("当前会话超过 100 轮，请使用命令行分批导出。")
        python = HOME / "eval" / ".venv" / "bin" / "python"
        if not python.is_file(): raise RuntimeError("尚未安装 EvalScope 评测环境。")
        try:
            result = subprocess.run([str(python),str(HOME/"eval"/"langgraph_eval.py"),"--import-runs",*runs],
                                    cwd=HOME,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=120,check=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Trace 导出超时，请稍后重试。") from exc
        if result.returncode != 0: raise RuntimeError("Trace 导出失败，请检查 EvalScope 环境和运行记录。")
        marker = "结果目录:"
        paths = [line.split(marker,1)[1].strip() for line in result.stdout.splitlines() if marker in line]
        if len(paths)!=1: raise RuntimeError("Trace 报告路径无法确认。")
        report=Path(paths[0]).resolve()
        if report.parent != (HOME/"eval"/"reports").resolve() or not re.fullmatch(r"replay_[a-f0-9]{10}",report.name):
            raise RuntimeError("Trace 报告路径无效。")
        return {"report_id":report.name,"count":len(runs),"root_path":str(report.parent)}
    finally:
        lock.close()


def use_document(sid, path, vendor):
    if not isinstance(path, str) or not isinstance(vendor, str):
        raise ValueError("请选择 PDF 和厂商")
    lock = lock_session(sid)
    try:
        with SqliteSaver.from_conn_string(str(DB)) as saver:
            graph = probe(saver)
            if not graph.get_state(session_config(sid)).values:
                raise KeyError("会话不存在")
            return set_document(graph, session_config(sid), path, vendor)
    finally:
        lock.close()


def run_job(job_id, sid, text, lock):
    try:
        run_dir = init_run()
        conf = load_config()
        with SqliteSaver.from_conn_string(str(DB)) as saver:
            graph = make_graph(saver, conf, run_dir, EXTRACT_PYTHON)
            result = apply_turn(graph, session_config(sid), text, run_dir / "events.jsonl", conf["model"])
        with JOBS_LOCK:
            JOBS[job_id].update(state="done", answer=result.get("answer", ""), run_id=run_dir.name)
    except (RuntimeError, ValueError, OSError, KeyError, IndexError) as exc:
        with JOBS_LOCK:
            JOBS[job_id].update(state="error", error=str(exc)[:500])
    except Exception:
        with JOBS_LOCK:
            JOBS[job_id].update(state="error", error="运行失败，请检查服务器日志。")
    finally:
        lock.close()


def start_job(sid, text):
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        raise ValueError("消息不能为空或超过 10000 个字符")
    if not snapshot(sid):
        raise KeyError("会话不存在")
    lock = lock_session(sid)
    job_id = uuid.uuid4().hex
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "session_id": sid, "state": "running"}
    threading.Thread(target=run_job, args=(job_id, sid, text.strip(), lock), daemon=True).start()
    return job_id


def documents():
    rows = []
    for name in ("pdf_ST", "pdf_TI", "Multi_package_TIpdf"):
        folder = ROOT / name
        if folder.is_dir():
            for path in sorted(folder.iterdir(), key=lambda x: x.name.casefold()):
                if path.is_file() and path.suffix.lower() == ".pdf":
                    rows.append({"name": path.name, "path": str(path), "folder": name})
    return rows


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def response(self, code, data, content_type="application/json; charset=utf-8"):
        payload = json.dumps(data, ensure_ascii=False).encode() if isinstance(data, (dict, list)) else data
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:")
        self.end_headers()
        self.wfile.write(payload)

    def safe_host(self):
        host = self.headers.get("Host", "").split(":")[0].lower()
        return host in ("localhost", "127.0.0.1")

    def authorize(self):
        if not self.safe_host() or self.headers.get("X-Agent-Token") != TOKEN:
            return False
        origin = self.headers.get("Origin")
        if origin:
            parsed = urlparse(origin)
            if parsed.scheme != "http" or parsed.netloc != self.headers.get("Host"):
                return False
        return True

    def do_GET(self):
        if not self.safe_host():
            return self.response(403, {"error": "请求来源不允许"})
        path = urlparse(self.path).path
        try:
            if path in ("/", "/index.html", "/app.js", "/style.css"):
                file = WEB / ("index.html" if path == "/" else path[1:])
                kind = {"html": "text/html", "js": "application/javascript", "css": "text/css"}[file.suffix[1:]]
                return self.response(200, file.read_bytes(), kind + "; charset=utf-8")
            if path == "/api/bootstrap":
                return self.response(200, {"token": TOKEN, "vendors": VENDORS})
            if not self.authorize():
                return self.response(403, {"error": "无效的请求"})
            if path == "/api/sessions":
                return self.response(200, {"sessions": list_sessions()})
            if path == "/api/documents":
                return self.response(200, {"documents": documents()})
            if path == "/api/jobs":
                sid = parse_qs(urlparse(self.path).query).get("session_id", [""])[0]
                session_config(sid)
                with JOBS_LOCK:
                    active = next((dict(job) for job in reversed(list(JOBS.values())) if job["session_id"] == sid and job["state"] == "running"), None)
                return self.response(200, {"job": active})
            match = re.fullmatch(r"/api/sessions/([A-Za-z0-9_-]{1,80})", path)
            if match:
                return self.response(200, snapshot(match.group(1)))
            match = re.fullmatch(r"/api/jobs/([a-f0-9]{32})", path)
            if match:
                with JOBS_LOCK:
                    job = dict(JOBS.get(match.group(1), {}))
                return self.response(200 if job else 404, job or {"error": "任务不存在"})
            return self.response(404, {"error": "未找到"})
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return self.response(400, {"error": str(exc).strip("'")})

    def do_POST(self):
        if not self.authorize():
            return self.response(403, {"error": "无效的请求"})
        path = urlparse(self.path).path
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size > 50000:
                raise ValueError("请求内容过大")
            data = json.loads(self.rfile.read(size) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("请求格式无效")
            if path == "/api/sessions":
                sid = create_session()
                return self.response(201, {"id": sid})
            match = re.fullmatch(r"/api/sessions/([A-Za-z0-9_-]{1,80})/(document|messages|rename|delete|trace)", path)
            if match:
                sid, action = match.groups()
                if action == "trace":
                    return self.response(200, export_session_traces(sid))
                if action == "document":
                    return self.response(200, {"context": use_document(sid, data.get("path"), data.get("vendor"))})
                if action == "rename":
                    return self.response(200, {"title": rename_session(sid, data.get("title"))})
                if action == "delete":
                    delete_session(sid)
                    return self.response(200, {"deleted": True})
                return self.response(202, {"job_id": start_job(sid, data.get("text"))})
            return self.response(404, {"error": "未找到"})
        except (OSError, ValueError, KeyError, RuntimeError, json.JSONDecodeError) as exc:
            return self.response(400, {"error": str(exc).strip("'")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    setup_db()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print("Agent 网页服务已启动：http://127.0.0.1:%s" % args.port, flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__ == "__main__":
    main()

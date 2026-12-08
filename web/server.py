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


def snapshot(sid):
    config = session_config(sid)
    with SqliteSaver.from_conn_string(str(DB)) as saver:
        graph = probe(saver)
        snap = graph.get_state(config)
        if not snap.values:
            raise KeyError("会话不存在")
        state = snap.values
        messages = []
        for item in state.get("messages", []):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        return {"id": sid, "messages": messages, "interrupted": bool(snap.next),
                "context": {k: state.get(k) for k in ("current_pdf", "vendor", "last_run_id", "selected_package")}}


def list_sessions():
    with sqlite3.connect(str(DB)) as connection:
        rows = connection.execute("SELECT thread_id, MAX(rowid) AS last_row FROM checkpoints WHERE checkpoint_ns = '' GROUP BY thread_id ORDER BY last_row DESC LIMIT 100").fetchall()
    result = []
    for sid, _ in rows:
        try:
            data = snapshot(sid)
            first = next((m["content"] for m in data["messages"] if m["role"] == "user"), "")
            doc = data["context"]["current_pdf"]
            data["title"] = first[:36] or (Path(doc).name if doc else "新会话")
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
            match = re.fullmatch(r"/api/sessions/([A-Za-z0-9_-]{1,80})/(document|messages)", path)
            if match:
                sid, action = match.groups()
                if action == "document":
                    return self.response(200, {"context": use_document(sid, data.get("path"), data.get("vendor"))})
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

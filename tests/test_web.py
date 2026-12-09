"""离线测试网页接口；不调用真实模型。"""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT))
spec = importlib.util.spec_from_file_location("web_server", AGENT / "web" / "server.py")
web = importlib.util.module_from_spec(spec)
spec.loader.exec_module(web)

class WebTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.patches = [
            patch.object(web, "SESSIONS", self.root / "sessions"),
            patch.object(web, "DB", self.root / "sessions" / "checkpoints.sqlite"),
            patch.object(web, "load_config", return_value={"model":"mock","api_key":"mock","base_url":"https://example.invalid"}),
        ]
        for item in self.patches: item.start()
        self.original_make_graph = web.make_graph
        self.seen = []
        def model(messages, *args):
            if args[-1] == []:
                return {"choices":[{"message":{"role":"assistant","content":'{"intent":"unknown","pin":null,"package":null}'}}]}
            self.seen.append(messages)
            return {"choices":[{"message":{"role":"assistant","content":"模拟回答"}}]}
        def graph(saver, conf, run_dir, python):
            return self.original_make_graph(saver, conf, run_dir, python, model_call=model)
        self.patches.append(patch.object(web,"make_graph",side_effect=graph));self.patches[-1].start()
        def init_run():
            p = self.root / ("run" + str(time.time_ns()))
            p.mkdir()
            return p
        self.patches.append(patch.object(web,"init_run",side_effect=init_run));self.patches[-1].start()
        web.setup_db()
        self.server = web.ThreadingHTTPServer(("127.0.0.1",0),web.Handler)
        self.worker=threading.Thread(target=self.server.serve_forever,daemon=True);self.worker.start()
        self.base="http://127.0.0.1:"+str(self.server.server_port)
    def tearDown(self):
        self.server.shutdown();self.server.server_close();self.worker.join()
        for item in reversed(self.patches): item.stop()
        self.temp.cleanup()
    def request(self,path,data=None,auth=True,origin=None):
        headers={}
        if auth: headers["X-Agent-Token"]=web.TOKEN
        if origin: headers["Origin"]=origin
        body=None
        if data is not None:
            headers["Content-Type"]="application/json";body=json.dumps(data).encode()
        with urlopen(Request(self.base+path,data=body,headers=headers),timeout=5) as r:
            return json.load(r)
    def test_progress_and_extraction_warnings_are_distinct(self):
        items = [
            {"role":"user", "content":"抽取"},
            {"role":"assistant", "content":"开始抽取", "tool_calls":[{"id":"x", "function":{"name":"extract_single_pdf"}}]},
            {"role":"tool", "tool_call_id":"x", "content":json.dumps({"warnings":[{"message":"GPU 清理警告"}]})},
            {"role":"assistant", "content":"完成"},
            {"role":"user", "content":"后续查询"},
            {"role":"assistant", "content":"查询结果"},
        ]
        shown = web.display_messages(items)
        self.assertEqual([m.get("kind") for m in shown], [None, "progress", "warning", "answer", None, "answer"])
        self.assertEqual(shown[2]["content"], "GPU 清理警告")
        self.assertEqual(web.display_messages([{"role":"tool", "tool_call_id":"unknown", "content":"not json"}]), [])

    def test_session_and_multi_turn(self):
        with self.assertRaises(HTTPError):
            self.request("/api/sessions",auth=False)
        with self.assertRaises(HTTPError):
            self.request("/api/sessions",{},origin="https://evil.example")
        sid=self.request("/api/sessions",{})["id"]
        pdf=self.root/"test.pdf";pdf.write_bytes(b"%PDF-1.4")
        self.request("/api/sessions/"+sid+"/document",{"path":str(pdf),"vendor":"ST"})
        for message in ("你好","请记住刚才的内容"):
            job=self.request("/api/sessions/"+sid+"/messages",{"text":message})["job_id"]
            for _ in range(100):
                result=self.request("/api/jobs/"+job)
                if result["state"]!="running":break
                time.sleep(.01)
            self.assertEqual(result["state"],"done")
        data=self.request("/api/sessions/"+sid)
        self.assertEqual(data["context"]["current_pdf"],str(pdf))
        self.assertEqual(len(data["messages"]),4)
        self.assertTrue(any(m.get("content")=="你好" for m in self.seen[1]))
        self.assertTrue(any(x["id"]==sid for x in self.request("/api/sessions")["sessions"]))


    def test_export_trace_is_scoped_to_selected_session(self):
        from types import SimpleNamespace
        sid=self.request("/api/sessions",{})["id"]
        other=self.request("/api/sessions",{})["id"]
        runs=self.root/"runs";runs.mkdir()
        for name,owner in (("run_a",sid),("run_b",other)):
            p=runs/name;p.mkdir()
            (p/"events.jsonl").write_text(json.dumps({"event":"start","session_id":owner})+"\n")
        exe=self.root/"eval"/".venv"/"bin"/"python";exe.parent.mkdir(parents=True);exe.touch()
        report=self.root/"eval"/"reports"/"replay_123456abcd"
        fake=SimpleNamespace(returncode=0,stdout="评测模式: replay ；结果目录: "+str(report)+"\n")
        with patch.object(web,"HOME",self.root), patch.object(web,"RUNS",runs), patch.object(web.subprocess,"run",return_value=fake) as call:
            result=self.request("/api/sessions/"+sid+"/trace",{})
        self.assertEqual(result,{"report_id":"replay_123456abcd","count":1,"root_path":str(report.parent)})
        self.assertIn("run_a",call.call_args.args[0]);self.assertNotIn("run_b",call.call_args.args[0])

    def test_rename_and_delete_sessions(self):
        first=self.request("/api/sessions",{})["id"]
        second=self.request("/api/sessions",{})["id"]
        self.assertEqual(self.request("/api/sessions/"+first+"/rename",{"title":"  芯片测试  "})["title"],"芯片测试")
        self.assertEqual(self.request("/api/sessions/"+first)["title"],"芯片测试")
        self.assertEqual(next(x for x in self.request("/api/sessions")["sessions"] if x["id"]==first)["title"],"芯片测试")
        self.assertEqual(self.request("/api/sessions/"+second)["title"],"新会话")
        for invalid in ("", "  ", "x"*81, "标题\n换行"):
            with self.assertRaises(HTTPError):
                self.request("/api/sessions/"+first+"/rename",{"title":invalid})
        lock=web.lock_session(first)
        try:
            with self.assertRaises(HTTPError):
                self.request("/api/sessions/"+first+"/delete",{})
            self.assertEqual(self.request("/api/sessions/"+first)["title"],"芯片测试")
        finally:
            lock.close()
        self.assertTrue(self.request("/api/sessions/"+first+"/delete",{})["deleted"])
        with self.assertRaises(HTTPError):
            self.request("/api/sessions/"+first)
        self.assertEqual(self.request("/api/sessions/"+second)["title"],"新会话")
        self.assertNotIn(first,[x["id"] for x in self.request("/api/sessions")["sessions"]])
        with self.assertRaises(HTTPError):
            self.request("/api/sessions/"+first+"/rename",{"title":"不存在"})

if __name__=="__main__": unittest.main()

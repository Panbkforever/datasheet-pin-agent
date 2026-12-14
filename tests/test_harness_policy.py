"""Offline checks for the conversation runtime policy and document transitions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langgraph.checkpoint.sqlite import SqliteSaver
from chat import apply_turn, set_document, status
from chat_graph import build_chat_graph, extraction_requested
from session_state import transition_document
from tool_policy import check_tool_call


def reply_tool(name, args):
    return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def reply_text(text): return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class PolicyTest(unittest.TestCase):
    def test_policy_guards(self):
        doc={"current_pdf":"/tmp/a.pdf", "vendor":"ST", "last_run_id":"run_a"}
        def check(name,args,text="查询 B1",extracted=None):
            return check_tool_call(name,args,doc,text,extracted,extraction_requested)
        extract={"pdf_path":"/tmp/a.pdf","vendor":"ST"}
        self.assertEqual(check("extract_single_pdf",extract)["reason"],"extraction_not_requested")
        self.assertEqual(check("extract_single_pdf",extract,"提取",{"status":"completed"})["reason"],"already_run")
        self.assertEqual(check("extract_single_pdf",{**extract,"pdf_path":"/tmp/b.pdf"},"提取")["reason"],"document_mismatch")
        self.assertEqual(check("find_pin_in_all_packages",{"run_id":"old_run","pin":"B1"})["reason"],"run_mismatch")
        self.assertTrue(check("find_pin_in_all_packages",{"run_id":"old_run","pin":"B1"},"查询 old_run 的 B1")["allowed"])
        self.assertFalse(check("find_pin_in_all_packages",{"run_id":"old_run","pin":"B1"},"查询 xold_run 的 B1")["allowed"])
        self.assertFalse(check("find_package_pins",{"run_id":"run_a","package":"P","offset":True})["allowed"])
        self.assertFalse(check("unknown",{})["allowed"])

    def test_document_transitions(self):
        previous={"current_pdf":"/tmp/a.pdf","vendor":"ST","last_run_id":"run_a","selected_package":"P"}
        same=transition_document(previous,{"current_pdf":"/tmp/a.pdf","vendor":"ST"})
        self.assertEqual(same["last_run_id"],"run_a")
        for target in ({"current_pdf":"/tmp/b.pdf","vendor":"ST"},{"current_pdf":"/tmp/a.pdf","vendor":"TI"}):
            changed=transition_document(previous,target)
            self.assertIsNone(changed["last_run_id"]); self.assertIsNone(changed["selected_package"])

    def test_blocked_call_is_traced_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); pdf=d/"a.pdf"; pdf.write_bytes(b"%PDF")
            responses=iter([reply_tool("extract_single_pdf",{"pdf_path":str(pdf),"vendor":"ST"}),reply_text("未执行")])
            def model(messages,*args):
                if args[-1] == []: return reply_text('{"intent":"unknown"}')
                return next(responses)
            calls=[]; cfg={"configurable":{"thread_id":"one"},"recursion_limit":32}
            with SqliteSaver.from_conn_string(str(d/"db")) as saver:
                g=build_chat_graph(checkpointer=saver,model="mock",key="mock",base_url="mock",trace=d/"events.jsonl",runs_dir=d,run_dir=d,python="python",model_call=model,extract=lambda *a:calls.append(1))
                set_document(g,cfg,str(pdf),"ST")
                apply_turn(g,cfg,"查询 B1",d/"events.jsonl","mock")
            events=[json.loads(line) for line in (d/"events.jsonl").read_text().splitlines()]
            self.assertEqual(calls,[])
            self.assertTrue(any(e["event"]=="tool_policy" and e["reason"]=="extraction_not_requested" for e in events))
            self.assertFalse(any(e["event"]=="tool_execution" and e.get("tool")=="extract_single_pdf" for e in events))
            self.assertTrue(any(e["event"]=="tool_result" and e["result"]["status"]=="error" for e in events))

    def test_switch_then_explicit_history_does_not_rebind(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp); a=d/"a.pdf"; b=d/"b.pdf"
            a.write_bytes(b"%PDF"); b.write_bytes(b"%PDF")
            responses=iter([reply_tool("find_pin_in_all_packages",{"run_id":"old_run","pin":"B1"}),reply_text("历史结果")])
            def model(messages,*args):
                if args[-1] == []: return reply_text('{"intent":"query_pin","pin":"B1"}')
                return next(responses)
            cfg={"configurable":{"thread_id":"one"},"recursion_limit":32}
            with SqliteSaver.from_conn_string(str(d/"db")) as saver:
                g=build_chat_graph(checkpointer=saver,model="mock",key="mock",base_url="mock",trace=d/"events.jsonl",runs_dir=d,run_dir=d,python="python",model_call=model)
                set_document(g,cfg,str(a),"ST")
                g.update_state(cfg,{"last_run_id":"old_run","selected_package":"PKG_A"},as_node="model")
                set_document(g,cfg,str(b),"ST")
                self.assertIsNone(status(g,cfg)["last_run_id"]); self.assertIsNone(status(g,cfg)["selected_package"])
                with patch("chat_graph.find_pin_in_all_packages",return_value={"status":"ok","matches":[]}) as query:
                    apply_turn(g,cfg,"查询历史运行 old_run 的 B1",d/"events.jsonl","mock")
                    query.assert_called_once()
                self.assertIsNone(status(g,cfg)["last_run_id"]); self.assertIsNone(status(g,cfg)["selected_package"])

if __name__ == "__main__": unittest.main()

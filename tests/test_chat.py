"""离线测试多轮状态、会话恢复和工具授权。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from langgraph.checkpoint.sqlite import SqliteSaver
from chat import apply_turn, make_graph, set_document, status
from chat_graph import extraction_requested, recent_messages

def tool(name,args):
    return {"choices":[{"message":{"role":"assistant","content":None,"tool_calls":[
        {"id":"1","type":"function","function":{"name":name,"arguments":json.dumps(args)}}]}}]}
def final(text):
    return {"choices":[{"message":{"role":"assistant","content":text}}]}

class ChatTest(unittest.TestCase):
    def test_restore_switch_and_session_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"first.pdf";pdf.write_bytes(b"%PDF")
            pdf2=p/"second.pdf";pdf2.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"first"},"recursion_limit":32}
            called=[]
            def extract(*args):called.append(True);return {"status":"completed"}
            replies=iter([tool("set_document_context",{"pdf_path":str(pdf),"vendor":"ST"}),
                          tool("extract_single_pdf",{"pdf_path":str(pdf),"vendor":"ST"}),final("完成")])
            def model(*args):return next(replies)
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                r=p/"r1";r.mkdir()
                graph=make_graph(saver,conf,r,"python",model,extract)
                result=apply_turn(graph,cfg,"提取 "+str(pdf)+" ST",r/"events.jsonl","mock")
                self.assertEqual(result["last_run_id"],"r1")
                self.assertEqual(len(called),1)
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                r=p/"r2";r.mkdir(); seen=[]
                def reply(messages,*args):seen.extend(messages);return final("这是上次的文件")
                graph=make_graph(saver,conf,r,"python",reply,extract)
                self.assertEqual(status(graph,cfg)["last_run_id"],"r1")
                apply_turn(graph,cfg,"刚才的是哪个文件？",r/"events.jsonl","mock")
                self.assertIn(str(pdf),json.dumps(seen,ensure_ascii=False))
                self.assertEqual(len(called),1)
                set_document(graph,cfg,str(pdf2),"ST")
                self.assertIsNone(status(graph,cfg)["last_run_id"])
                self.assertEqual(graph.get_state(cfg).next,())
                other={"configurable":{"thread_id":"second"}}
                self.assertIsNone(status(graph,other)["current_pdf"])

    def test_no_implicit_extraction(self):
        self.assertFalse(extraction_requested("不要重新提取，只查询引脚"))
        self.assertFalse(extraction_requested("请查询 DIR 引脚"))
        self.assertTrue(extraction_requested("请提取这份手册"))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"a.pdf";pdf.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"t"},"recursion_limit":32}
            invoked=[]
            responses=iter([tool("extract_single_pdf",{"pdf_path":str(pdf),"vendor":"ST"}),final("未运行")])
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                g=make_graph(saver,conf,p,"python",lambda *a:next(responses),lambda *a:invoked.append(1))
                set_document(g,cfg,str(pdf),"ST")
                apply_turn(g,cfg,"查询 DIR 引脚",p/"events.jsonl","mock")
                self.assertEqual(invoked,[])

    def test_switched_document_cannot_use_old_result_implicitly(self):
        from unittest.mock import patch
        import chat_graph
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"new.pdf";pdf.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"t"},"recursion_limit":32}
            responses=iter([tool("find_package_pins",{"run_id":"old_run","package":"a"}),final("请先处理当前文档")])
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                g=make_graph(saver,conf,p,"python",lambda *a:next(responses),lambda *a:None)
                set_document(g,cfg,str(pdf),"ST")
                with patch.object(chat_graph,"find_package_pins") as query:
                    apply_turn(g,cfg,"查询当前文档的 a 封装",p/"events.jsonl","mock")
                    query.assert_not_called()
                events=[json.loads(x) for x in (p/"events.jsonl").read_text().splitlines()]
                self.assertEqual(next(x["result"]["status"] for x in events if x["event"]=="tool_result"),"error")

    def test_history_preserves_full_tool_turn(self):
        messages=[]
        for n in range(12):
            messages.extend([{"role":"user","content":str(n)},
                             {"role":"assistant","tool_calls":[{"id":str(n)}]},
                             {"role":"tool","tool_call_id":str(n)}])
        kept=recent_messages(messages,10)
        self.assertEqual(len(kept),30)
        self.assertEqual(kept[0]["content"],"2")
        self.assertEqual(kept[1]["tool_calls"][0]["id"],kept[2]["tool_call_id"])

if __name__=="__main__": unittest.main()

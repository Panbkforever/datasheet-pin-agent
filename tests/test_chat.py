"""离线测试多轮状态、会话恢复和工具授权。"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from langgraph.checkpoint.sqlite import SqliteSaver
from chat import apply_turn, make_graph as original_make_graph, set_document, status
from chat_graph import extraction_requested, recent_messages, parse_task_intent, inspect_tool_results
from query_tools import find_pin_in_all_packages

def tool(name,args):
    return {"choices":[{"message":{"role":"assistant","content":None,"tool_calls":[
        {"id":"1","type":"function","function":{"name":name,"arguments":json.dumps(args)}}]}}]}
def final(text):
    return {"choices":[{"message":{"role":"assistant","content":text}}]}

def make_graph(saver, conf, run_dir, python, model_call=None, extract=None):
    # Existing tests exercise the execution model, with classification stubbed separately.
    def model(messages, *args):
        if args[-1] == []:
            return final('{"intent":"unknown","pin":null,"package":null}')
        return model_call(messages, *args)
    return original_make_graph(saver, conf, run_dir, python, model if model_call else None, extract)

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

    def test_intent_validation_and_tool_result_checks(self):
        self.assertEqual(parse_task_intent(final('{"intent":"query_pin","pin":"B1","package":null}'))["pin"], "B1")
        self.assertEqual(parse_task_intent(final('{"intent":"invented"}'))["intent"], "unknown")
        self.assertEqual(parse_task_intent(final('not JSON'))["intent"], "unknown")
        check=inspect_tool_results([{"tool":"find_package_pins","result":{"status":"ok","total":0,"pins":[]}},
                                    {"tool":"extract_single_pdf","result":{"status":"error","message":"failed"}}])
        self.assertTrue(check["has_error"])
        self.assertTrue(check["has_not_found"])

    def test_multi_package_pin_query(self):
        with tempfile.TemporaryDirectory() as d:
            runs=Path(d);out=runs/"run1"/"output";out.mkdir(parents=True)
            data=[{"pkg": name,"group_list":[{"group":"pins","pin_list":[{"pin_no":"B1","pin_name":name}]}]} for name in ("PKG1","PKG2")]
            (out/"pin_package_extract.json").write_text(json.dumps(data))
            result=find_pin_in_all_packages(runs,"run1","B1")
            self.assertEqual(result["package_count"],2)
            self.assertEqual({x["package"] for x in result["matches"]},{"PKG1","PKG2"})
            self.assertEqual(find_pin_in_all_packages(runs,"run1","C7")["status"],"not_found")
            self.assertEqual(find_pin_in_all_packages(runs,"../run1","B1")["status"],"error")

    def test_missing_result_preflight_avoids_tool_calls(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"a.pdf";pdf.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"t"},"recursion_limit":32}
            calls=[]
            def model(messages,*args):
                calls.append(args[-1])
                return final('{"intent":"query_pin","pin":"B1","package":null}')
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                g=original_make_graph(saver,conf,p,"python",model,lambda *a:self.fail("must not extract"))
                set_document(g,cfg,str(pdf),"ST")
                result=apply_turn(g,cfg,"查询 B1 引脚",p/"events.jsonl","mock")
                self.assertIn("没有关联的抽取结果",result["answer"])
                self.assertEqual(len(calls),1)
                self.assertEqual(result["task_intent"]["pin"],"B1")

    def test_failed_classification_falls_back_and_does_not_authorize_extract(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"a.pdf";pdf.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"t"},"recursion_limit":32}
            responses=iter([tool("extract_single_pdf",{"pdf_path":str(pdf),"vendor":"ST"}),final("未运行")])
            def model(messages,*args):
                if args[-1] == []: return final("not json")
                return next(responses)
            invoked=[]
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                g=original_make_graph(saver,conf,p,"python",model,lambda *a:invoked.append(1))
                set_document(g,cfg,str(pdf),"ST")
                result=apply_turn(g,cfg,"只查 B1",p/"events.jsonl","mock")
                self.assertEqual(result["task_intent"]["intent"],"unknown")
                self.assertEqual(invoked,[])
                self.assertTrue(result["tool_check"]["has_error"])

    def test_unspecified_package_queries_all_matches(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);pdf=p/"a.pdf";pdf.write_bytes(b"%PDF")
            conf={"model":"mock","api_key":"mock","base_url":"mock"}
            cfg={"configurable":{"thread_id":"t"},"recursion_limit":32}
            replies=iter([tool("find_package_pins",{"run_id":"run1","package":"PKG1","pin":"B1"}),final("有两个封装")])
            def model(messages,*args):
                if args[-1] == []:
                    return final('{"intent":"query_pin","pin":"B1","package":null}')
                return next(replies)
            both={"status":"ok","matches":[{"package":"PKG1"},{"package":"PKG2"}],"package_count":2,"accuracy_verified":False}
            with SqliteSaver.from_conn_string(str(p/"db")) as saver:
                g=original_make_graph(saver,conf,p,"python",model,lambda *a:self.fail("must not extract"))
                set_document(g,cfg,str(pdf),"ST")
                g.update_state(cfg,{"last_run_id":"run1"},as_node="model")
                with patch("chat_graph.find_pin_in_all_packages",return_value=both.copy()) as across, patch("chat_graph.find_package_pins") as single:
                    result=apply_turn(g,cfg,"B1 引脚信息",p/"events.jsonl","mock")
                    across.assert_called_once();single.assert_not_called()
                self.assertEqual(result["tool_results"][0]["result"]["package_count"],2)
                self.assertEqual(result["tool_results"][0]["result"]["scope"],"all_packages")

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

"""Offline graph/trace/evaluation contract tests; no paid models or PDF extraction."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

AGENT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AGENT))
spec=importlib.util.spec_from_file_location("langgraph_eval", AGENT/"eval"/"langgraph_eval.py")
evalmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(evalmod)

class TraceEvalTest(unittest.TestCase):
    def test_multiturn_trace_tracks_actual_tools_and_separate_spans(self):
        case=next(json.loads(line) for line in evalmod.CASE_PATH.read_text().splitlines() if '"id":"multi_turn"' in line)
        with tempfile.TemporaryDirectory() as d:
            result=evalmod.run_case(case,"mock",Path(d))
            self.assertTrue(result["process_passed"])
            self.assertEqual(len(result["turns"]),2)
            traces=[]
            for turn in result["turns"]:
                events=[json.loads(line) for line in Path(turn["trace"]).read_text().splitlines()]
                ids={e.get("trace_id") for e in events}
                self.assertEqual(len(ids),1);self.assertNotIn(None,ids);traces.append(ids.pop())
                spans=[e for e in events if e["event"]=="span_end"]
                self.assertTrue(any(e.get("name")=="agent_turn" and e.get("status")=="ok" for e in spans))
                self.assertTrue(any(e.get("name")=="tool_execution" and e.get("status")=="ok" for e in spans))
                self.assertEqual(len([e for e in events if e["event"]=="model_usage"]),3)
                actual=[e for e in events if e["event"]=="tool_execution"]
                self.assertEqual(actual[0]["tool"],"find_pin_in_all_packages")
                self.assertTrue(actual[0].get("tool_call_id"))
            self.assertNotEqual(*traces)

    def test_scoring_uses_actual_tool_not_model_proposal(self):
        spec={"required_tools":["find_pin_in_all_packages"],"forbidden_tools":["extract_single_pdf"]}
        events=[{"event":"final","trace_id":"t"},{"event":"tool_call","tool":"find_package_pins","trace_id":"t"},
                {"event":"tool_execution","tool":"find_pin_in_all_packages","trace_id":"t"},
                {"event":"span_end","name":"agent_turn","status":"ok","trace_id":"t"}]
        self.assertTrue(evalmod.score_turn(spec,events)["passed"])
        events.append({"event":"tool_execution","tool":"extract_single_pdf","trace_id":"t"})
        self.assertFalse(evalmod.score_turn(spec,events)["passed"])

if __name__=="__main__": unittest.main()

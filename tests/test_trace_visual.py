"""EvalScope trace conversion tests; only run when its optional environment is installed."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

AGENT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(AGENT/'eval'))
try:
    from trace_adapter import convert_traces
except ImportError:
    convert_traces=None

@unittest.skipIf(convert_traces is None,"需要 EvalScope 环境")
class TraceVisualTest(unittest.TestCase):
    def write_events(self,root,name,events):
        p=Path(root)/name;p.write_text('\n'.join(json.dumps(x) for x in events)+'\n');return p
    def test_real_execution_redirect_and_model_usage(self):
        events=[
            {"event":"start","request":"B1","model":"mock","trace_id":"tid"},
            {"event":"model_usage","span_id":"m1","usage":{"prompt_tokens":12,"completion_tokens":3,"total_tokens":15}},
            {"event":"model_output","span_id":"m1","content":None},
            {"event":"span_end","name":"agent_model","span_id":"m1","status":"ok","duration_ms":8},
            {"event":"tool_call","tool":"find_package_pins","tool_call_id":"c1","arguments":{"pin":"B1"}},
            {"event":"tool_execution","tool":"find_pin_in_all_packages","tool_call_id":"c1","arguments":{"pin":"B1"},"span_id":"s1"},
            {"event":"span_end","name":"tool_execution","span_id":"s1","duration_ms":2,"status":"ok"},
            {"event":"tool_result","tool":"find_package_pins","tool_call_id":"c1","result":{"status":"ok","matches":[]}},
            {"event":"final","answer":"完成"},
            {"event":"span_end","name":"agent_turn","status":"ok","duration_ms":12},
        ]
        with tempfile.TemporaryDirectory() as d:
            trace,messages=convert_traces([self.write_events(d,'trace',events)])
        calls=[e for e in trace.events if e.type.value=='tool_call']
        self.assertEqual(calls[0].payload['name'],'find_package_pins')
        self.assertEqual(calls[0].payload['actual_tool'],'find_pin_in_all_packages')
        result=next(m for m in messages if m.role=='tool')
        self.assertIn('find_pin_in_all_packages',result.content)
        self.assertEqual(next(e for e in trace.events if e.type.value=='model_generate').token_usage['total'],15)
        end=next(e for e in trace.events if e.type.value=='run_end')
        self.assertIsNone(end.latency_ms)
        self.assertEqual(end.payload['total_duration_ms'],12)

    def test_preflight_final_does_not_invent_model_call(self):
        events=[{"event":"start","request":"抽取"},{"event":"final","answer":"请选择文件"}]
        with tempfile.TemporaryDirectory() as d:
            trace,messages=convert_traces([self.write_events(d,'trace',events)])
        self.assertFalse(any(e.type.value=='model_generate' for e in trace.events))
        self.assertTrue(any(m.role=='assistant' and m.content=='请选择文件' for m in messages))
        self.assertTrue(any(e.type.value=='submit' for e in trace.events))

    def test_missing_start_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):convert_traces([self.write_events(d,'trace',[{"event":"final"}])])

if __name__=='__main__': unittest.main()

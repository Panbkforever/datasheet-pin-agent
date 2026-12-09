"""Convert recorded JSONL events to EvalScope's agent trace and visible messages.

Only events actually present are represented; absent model outputs stay unavailable.
"""
import json
from datetime import datetime
from pathlib import Path
from evalscope.api.agent.trace import AgentTrace, AgentTraceEvent, EventType
from evalscope.api.messages import ChatMessageUser, ChatMessageAssistant, ChatMessageTool
from evalscope.api.tool import ToolCall, ToolFunction


def read_events(path):
    lines=Path(path).read_text(encoding="utf-8").splitlines()
    events=[json.loads(line) for line in lines if line.strip()]
    if not events or any(not isinstance(x,dict) for x in events):
        raise ValueError("Trace 文件为空或包含无效事件")
    return events


def convert_traces(paths):
    trace=AgentTrace(framework="datasheet-langgraph",strategy="recorded_events")
    messages=[];step=-1
    for turn,path in enumerate(paths,1):
        events=read_events(path)
        starts=[e for e in events if e.get("event")=="start"]
        if len(starts)!=1:
            raise ValueError("每个 Trace 必须包含唯一 start 事件")
        start=starts[0];request=str(start.get("request", ""))
        final=next((x for x in reversed(events) if x.get("event")=="final"),None)
        intent=next((x for x in events if x.get("event")=="task_intent"),None)
        usages={x.get("span_id"):x.get("usage") for x in events if x.get("event")=="model_usage"}
        outputs={x.get("span_id"):x.get("content") for x in events if x.get("event")=="model_output"}
        duration={x.get("span_id"):x.get("duration_ms") for x in events if x.get("event")=="span_end"}
        executions={x.get("tool_call_id"):x for x in events if x.get("event")=="tool_execution" and x.get("tool_call_id")}
        model_ends=[x for x in events if x.get("event")=="span_end" and x.get("name")=="agent_model" and x.get("status")=="ok"]
        last_model_id=model_ends[-1].get("span_id") if model_ends else None
        user_id=f"turn-{turn}-user"
        messages.append(ChatMessageUser(id=user_id,content=request))
        step+=1
        def emit(event_type,event,*,message_id=None,latency_ms=None,token_usage=None,payload=None):
            try: stamp=datetime.fromisoformat(str(event.get("time","")).replace("Z","+00:00")).timestamp()
            except ValueError: stamp=0.0
            trace.events.append(AgentTraceEvent(step=step,type=event_type,timestamp=stamp,message_id=message_id,
                latency_ms=latency_ms,token_usage=token_usage,payload=payload or {}))
        emit(EventType.RUN_START,start,message_id=user_id if turn>1 else None,
             payload={"turn":turn,"request":request,"trace_id":start.get("trace_id"),"run_id":start.get("run_id"),"source":"existing_jsonl"})
        current=None;calls={};pending=[];index=0
        for event in events:
            kind=event.get("event")
            if kind=="span_end" and event.get("name") in ("intent_model","agent_model"):
                step+=1;span_id=event.get("span_id");name=event.get("name")
                if span_id in outputs:
                    content=outputs[span_id] if outputs[span_id] is not None else "（模型未返回文本，可能请求了工具调用）"
                elif name=="intent_model":
                    content="任务理解结果："+json.dumps({k:intent.get(k) for k in ("intent","pin","package")} if intent else {},ensure_ascii=False)+"\n（模型原始回复未记录）"
                elif span_id==last_model_id and final:
                    content=str(final.get("answer") or "")
                else: content="（本次模型原始回复未记录；请查看关联工具调用）"
                current=ChatMessageAssistant(id=f"turn-{turn}-model-{span_id}",content=content,model=start.get("model"));messages.append(current)
                usage=usages.get(span_id);tokens=None
                if isinstance(usage,dict):
                    tokens={dest:usage[src] for src,dest in (("prompt_tokens","input"),("completion_tokens","output"),("total_tokens","total")) if isinstance(usage.get(src),int)} or None
                emit(EventType.MODEL_GENERATE,event,message_id=current.id,latency_ms=event.get("duration_ms"),token_usage=tokens,
                     payload={"phase":name,"status":event.get("status"),"raw_response_recorded":span_id in outputs or (name=="agent_model" and span_id==last_model_id and bool(final))})
                if event.get("status")!="ok": emit(EventType.ERROR,event,payload={"source":name,"message":str(event.get("error_type","模型调用失败"))})
            elif kind=="tool_call":
                if current is None:
                    step+=1;current=ChatMessageAssistant(id=f"turn-{turn}-legacy-model-{index}",content="（原始模型回复未记录）",model=start.get("model"));messages.append(current)
                index+=1;orig=event.get("tool_call_id") or f"legacy-{index}";uid=f"turn-{turn}-{orig}-{index}"
                args=event.get("arguments") if isinstance(event.get("arguments"),dict) else {}
                tool=event.get("tool") or "unknown";execution=executions.get(orig)
                calls[orig]=(uid,tool,execution);pending.append(orig)
                current.tool_calls=(current.tool_calls or [])+[ToolCall(id=uid,function=ToolFunction(name=tool,arguments=args),type="function")]
                emit(EventType.TOOL_CALL,event,message_id=current.id,payload={"id":uid,"name":tool,"arguments":args,
                     "actual_tool":execution.get("tool") if execution else None,"actual_arguments":execution.get("arguments") if execution else None})
            elif kind=="tool_result":
                orig=event.get("tool_call_id")
                if orig not in calls: orig=next((x for x in pending if x in calls),None)
                if orig is None: continue
                uid,tool,execution=calls.pop(orig);pending.remove(orig)
                result=event.get("result");actual=execution.get("tool") if execution else None
                note="实际工具："+(str(actual) if actual else "未记录实际执行（可能被拦截，或属于旧版日志）")
                content=note+"\n工具返回：\n"+json.dumps(result,ensure_ascii=False,indent=2)
                msg=ChatMessageTool(id=f"{uid}-result",tool_call_id=uid,function=tool,content=content);messages.append(msg)
                elapsed=duration.get(execution.get("span_id")) if execution else None
                emit(EventType.TOOL_RESULT,event,message_id=msg.id,latency_ms=elapsed,payload={"id":uid,"name":tool,"actual_tool":actual,
                     "preview":content[:500],"status":result.get("status") if isinstance(result,dict) else None})
            elif kind=="error":
                emit(EventType.ERROR,event,payload={"source":"agent","message":str(event.get("message","运行错误"))})
        if final:
            if not model_ends:
                step+=1;current=ChatMessageAssistant(id=f"turn-{turn}-final",content=str(final.get("answer") or ""),model=start.get("model"));messages.append(current)
                # A preflight response may be generated by code, not a model call.
                # Older final events with usage do provide evidence of a model call.
                if isinstance(final.get("usage"),dict):
                    u=final["usage"]
                    tokens={dst:u[src] for src,dst in (("prompt_tokens","input"),("completion_tokens","output"),("total_tokens","total")) if isinstance(u.get(src),int)} or None
                    emit(EventType.MODEL_GENERATE,final,message_id=current.id,token_usage=tokens,payload={"phase":"final","raw_response_recorded":True})
            emit(EventType.SUBMIT,final,message_id=current.id if current else None,payload={"final_answer":final.get("answer","")})
        end=next((e for e in reversed(events) if e.get("event")=="span_end" and e.get("name")=="agent_turn"),None)
        emit(EventType.RUN_END,end or events[-1],
             payload={"turn":turn,"status":end.get("status") if end else "unknown",
                      "total_duration_ms":end.get("duration_ms") if end else None,"note":"轨迹数据不代表质量评分"})
    return trace,messages

"""Local structured request spans; intentionally not an OpenTelemetry exporter."""
from contextlib import contextmanager
from contextvars import ContextVar
import time
import uuid

_current = ContextVar("agent_trace_context", default={})

def fields():
    return dict(_current.get())

@contextmanager
def trace_context(trace_id, session_id, run_id):
    token = _current.set({"trace_id": trace_id, "session_id": session_id, "run_id": run_id})
    try:
        yield
    finally:
        _current.reset(token)

@contextmanager
def span(record, path, name, **attributes):
    previous = fields()
    parent = previous.get("span_id")
    child = {**previous, "span_id": uuid.uuid4().hex[:16], "parent_span_id": parent}
    token = _current.set(child)
    started = time.monotonic()
    try:
        record(path, "span_start", name=name, attributes=attributes)
        yield
    except BaseException as exc:
        record(path, "span_end", name=name, status="error", error_type=type(exc).__name__, duration_ms=round((time.monotonic()-started)*1000, 2))
        raise
    else:
        record(path, "span_end", name=name, status="ok", duration_ms=round((time.monotonic()-started)*1000, 2))
    finally:
        _current.reset(token)

def traced_model(record, path, name, model_call, messages, model, key, base_url, tools):
    with span(record, path, name, model=model):
        response = model_call(messages, model, key, base_url, tools)
        record(path, "model_usage", name=name, model=model, usage=response.get("usage") if isinstance(response, dict) else None)
        try:
            message=response["choices"][0]["message"]
            content=message.get("content")
            record(path, "model_output", name=name, content=content if isinstance(content,str) else None)
        except (TypeError, KeyError, IndexError, AttributeError):
            pass
        return response

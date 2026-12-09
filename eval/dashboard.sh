#!/usr/bin/env bash
set -euo pipefail
AGENT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PORT="${EVALSCOPE_PORT:-19090}"
if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
  echo "端口 $PORT 已有服务；请先确认它是你的 EvalScope，再使用。"
  exit 0
fi
mkdir -p "$AGENT_DIR/eval/reports"
nohup "$AGENT_DIR/eval/.venv/bin/evalscope" service --host 127.0.0.1 --port "$PORT" --outputs "$AGENT_DIR/eval/reports" >>"$AGENT_DIR/eval/reports/dashboard.log" 2>&1 </dev/null &
for attempt in {1..20}; do
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    echo "EvalScope 本机服务已启动：127.0.0.1:$PORT"
    exit 0
  fi
  sleep 1
done
echo "启动失败，请查看 $AGENT_DIR/eval/reports/dashboard.log" >&2
exit 1

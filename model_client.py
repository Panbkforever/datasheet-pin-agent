"""GLM API 调用。"""
import json
import urllib.error
import urllib.request

def glm_request(messages, model, key, base_url, tools):
    payload = {"model": model, "messages": messages}
    if tools:
        payload["tools"] = tools
    body = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError("GLM API HTTP " + str(exc.code) + "；请检查模型、密钥及接口权限") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("GLM API 网络连接失败: " + str(exc.reason)) from exc

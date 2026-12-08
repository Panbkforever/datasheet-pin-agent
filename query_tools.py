"""查询已有抽取结果。"""
import json
from pathlib import Path

def list_extractions(runs_dir):
    rows = []
    if not runs_dir.exists():
        return {"results": [], "message": "尚无抽取结果。"}
    for folder in sorted(runs_dir.iterdir(), reverse=True):
        summary = folder / "output" / "pin_package_extract_info.json"
        result = folder / "output" / "pin_package_extract.json"
        if not folder.is_dir() or not summary.is_file() or not result.is_file():
            continue
        try:
            info = json.loads(summary.read_text(encoding="utf-8"))
            if not isinstance(info, dict): continue
            rows.append({"run_id":folder.name, "pdf":info.get("pdf"), "vendor":info.get("vendor"),
                         "packages":[x.get("pkg") for x in info.get("packages", []) if isinstance(x, dict)],
                         "pin_count":info.get("pin_count")})
        except (OSError, ValueError, TypeError):
            continue
    return {"results":rows[:100], "total":len(rows), "truncated":len(rows)>100}

def find_package_pins(runs_dir, run_id, package, pin=None, offset=0):
    if not isinstance(run_id,str) or not run_id or Path(run_id).name != run_id or run_id in (".",".."):
        return {"status":"error","message":"无效的运行编号"}
    if not isinstance(package,str) or not package.strip():
        return {"status":"error","message":"请提供封装名称"}
    if not isinstance(offset,int) or isinstance(offset,bool) or offset<0:
        return {"status":"error","message":"分页起点必须为非负整数"}
    if pin is not None and not isinstance(pin,str):
        return {"status":"error","message":"引脚编号或名称必须为字符串"}
    root=runs_dir.resolve()
    result=(root/run_id/"output"/"pin_package_extract.json").resolve()
    if root not in result.parents:
        return {"status":"error","message":"结果路径不在运行目录内"}
    try:
        data=json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status":"error","message":"结果不存在或 JSON 无法读取，请先列出已有结果"}
    if not isinstance(data,list):
        return {"status":"error","message":"结果格式不是预期的列表"}
    packages=[x for x in data if isinstance(x,dict) and isinstance(x.get("pkg"),str)]
    found=[x for x in packages if x["pkg"].strip().casefold()==package.strip().casefold()]
    if not found:
        return {"status":"not_found","message":"未找到该封装；不推断别名。","available_packages":[x["pkg"] for x in packages]}
    pins=[]
    for pkg in found:
        for group in pkg.get("group_list",[]):
            if not isinstance(group,dict): continue
            for entry in group.get("pin_list",[]):
                if not isinstance(entry,dict): continue
                if pin is not None and str(entry.get("pin_no","")).strip().casefold()!=pin.strip().casefold() and str(entry.get("pin_name","")).strip().casefold()!=pin.strip().casefold():
                    continue
                pins.append({"group":group.get("group"),**entry})
    limit=50
    return {"status":"ok","run_id":run_id,"package":found[0]["pkg"],"pin_filter":pin,
            "total":len(pins),"offset":offset,"pins":pins[offset:offset+limit],
            "next_offset":offset+limit if offset+limit<len(pins) else None,
            "accuracy_verified":False}




def find_pin_in_all_packages(runs_dir, run_id, pin):
    """Search an existing run across its recorded package names without guessing one."""
    if not isinstance(pin, str) or not pin.strip():
        return {"status": "error", "message": "请提供引脚编号或名称"}
    if not isinstance(run_id, str) or not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        return {"status": "error", "message": "无效的运行编号"}
    root = runs_dir.resolve()
    result = (root / run_id / "output" / "pin_package_extract.json").resolve()
    if root not in result.parents:
        return {"status": "error", "message": "结果路径不在运行目录内"}
    try:
        data = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "error", "message": "结果不存在或 JSON 无法读取"}
    if not isinstance(data, list):
        return {"status": "error", "message": "结果格式不是预期的列表"}
    packages = list(dict.fromkeys(x["pkg"] for x in data if isinstance(x, dict) and isinstance(x.get("pkg"), str) and x["pkg"].strip()))
    matches = []
    for package in packages:
        found = find_package_pins(runs_dir, run_id, package, pin)
        if found.get("status") != "ok":
            return {"status": "error", "message": "查询封装时失败", "detail": found}
        if found.get("total"):
            matches.append({"package": package, "pins": found["pins"], "total": found["total"], "next_offset": found["next_offset"]})
    return {"status": "ok" if matches else "not_found", "run_id": run_id, "pin_filter": pin,
            "matches": matches, "package_count": len(matches), "accuracy_verified": False,
            "message": "多个封装包含该引脚，应分别列出或询问用户" if len(matches) > 1 else ""}

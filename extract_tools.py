"""调用现有项目执行单文件抽取。"""
import json
from pathlib import Path
import subprocess
import time

ROOT = Path("/root/autodl-tmp")
VENDORS = ["TI", "ST", "NEXPERIA", "INFINEON", "GIGA", "ELAN", "ABOV"]

def log_details(log):
    warnings = []
    errors = []
    if log.exists():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            lower = line.lower()
            if "destroy_process_group() was not called" in lower:
                warnings.append({"category": "gpu_cleanup", "message": "PyTorch 退出时未显式清理 GPU 进程组。"})
            elif "warning:" in lower or "警告" in line:
                warnings.append({"category": "other", "message": line[:500]})
            elif "traceback (most recent call last)" in lower or " error:" in lower:
                errors.append(line[:500])
    return warnings[:10], errors[-5:]

def extract_single_pdf(args, run_dir, python):
    pdf = Path(args.get("pdf_path", "")).expanduser()
    vendor = str(args.get("vendor", "")).upper()
    if not pdf.is_absolute() or not pdf.is_file() or pdf.suffix.lower() != ".pdf":
        return {"status": "error", "message": "请提供存在的单个PDF绝对路径。"}
    if vendor not in VENDORS:
        return {"status": "error", "message": "请明确指定支持的厂商: " + ", ".join(VENDORS)}
    out = run_dir / "output"
    out.mkdir()
    command = [python, str(ROOT / "extract.py"), str(pdf), "-o", str(out),
               "--vendor", vendor, "--semantic-classify"]
    log = run_dir / "extract.log"
    start = time.monotonic()
    print("正在解析 PDF 并抽取引脚，请稍候；完整日志:", log, flush=True)
    with log.open("w", encoding="utf-8") as f:
        try:
            p = subprocess.run(command, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                               timeout=3600, check=False)
        except subprocess.TimeoutExpired:
            return {"status": "error", "message": "抽取超时", "log": str(log)}
    files = [out / "pin_package_extract.json", out / "pin_package_extract_info.json",
             out / "pin_package_extract_debug.json"]
    valid = {}
    summary = None
    for path in files:
        try:
            with path.open(encoding="utf-8") as f:
                value = json.load(f)
            if path.name == "pin_package_extract_info.json" and isinstance(value, dict):
                summary = {k: value.get(k) for k in ("pdf", "vendor", "package_count", "pin_count", "packages") if k in value}
            valid[path.name] = {"valid_json": True, "type": type(value).__name__,
                                "count": len(value) if isinstance(value, list) else None}
        except (OSError, ValueError):
            valid[path.name] = {"valid_json": False}
    warnings, errors = log_details(log)
    ok = p.returncode == 0 and all(v["valid_json"] for v in valid.values())
    return {"status": "completed" if ok else "error", "exit_code": p.returncode,
            "files": valid, "output_dir": str(out), "log": str(log),
            "warnings": warnings, "errors": errors, "summary": summary,
            "duration_seconds": round(time.monotonic()-start, 2),
            "accuracy_verified": False}

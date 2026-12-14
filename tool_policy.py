"""Validate every proposed conversation tool call before executing it."""
from pathlib import Path
import re

SCHEMAS = {
    "set_document_context": ({"pdf_path", "vendor"}, {"pdf_path", "vendor"}),
    "extract_single_pdf": ({"pdf_path", "vendor"}, {"pdf_path", "vendor"}),
    "list_extractions": (set(), set()),
    "find_pin_in_all_packages": ({"run_id", "pin"}, {"run_id", "pin"}),
    "find_package_pins": ({"run_id", "package"}, {"run_id", "package", "pin", "offset"}),
}


def check_tool_call(name, args, document, user_text, extracted, extraction_requested):
    def deny(reason, message): return {"allowed": False, "reason": reason, "message": message}
    if name not in SCHEMAS: return deny("unknown_tool", "未知工具。")
    if not isinstance(args, dict): return deny("invalid_arguments", "工具参数必须是对象。")
    required, allowed = SCHEMAS[name]
    if not required <= args.keys() or args.keys() - allowed:
        return deny("invalid_arguments", "工具参数缺失或包含不支持的字段。")
    for key, value in args.items():
        if key == "offset":
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return deny("invalid_arguments", "分页起点必须为非负整数。")
        elif not isinstance(value, str) or not value.strip():
            return deny("invalid_arguments", "工具参数必须是非空字符串。")
    if name == "extract_single_pdf":
        if not document.get("current_pdf") or not document.get("vendor"):
            return deny("missing_document", "请先明确提供 PDF 路径和厂商。")
        if not extraction_requested(user_text):
            return deny("extraction_not_requested", "本轮未明确要求抽取，不会自动运行。")
        if (Path(args["pdf_path"]).expanduser().resolve() != Path(document["current_pdf"]).resolve()
                or args["vendor"].upper() != document["vendor"]):
            return deny("document_mismatch", "工具参数与当前用户指定的文档不一致。")
        if extracted is not None:
            return deny("already_run", "本轮已执行抽取，不重复执行。")
    if name in ("find_package_pins", "find_pin_in_all_packages"):
        run_id = args["run_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
            return deny("invalid_arguments", "无效的运行编号。")
        explicit = bool(re.search(r"(?<![A-Za-z0-9_-])" + re.escape(run_id) + r"(?![A-Za-z0-9_-])", user_text))
        if run_id != document.get("last_run_id") and not explicit:
            return deny("run_mismatch", "该记录不是当前文件的最新结果；请明确指定运行编号，或先处理当前文件。")
    return {"allowed": True, "reason": "allowed", "message": ""}

"""Central document transition rules shared by all conversation entry points."""
from pathlib import Path

DOCUMENT_FIELDS = ("current_pdf", "vendor", "last_run_id", "selected_package")


def transition_document(previous, document):
    """Preserve result bindings only when both document and vendor are unchanged."""
    same = (previous.get("current_pdf") and document.get("current_pdf")
            and Path(previous["current_pdf"]).expanduser().resolve() == Path(document["current_pdf"]).expanduser().resolve()
            and previous.get("vendor") == document.get("vendor"))
    return {"current_pdf": document["current_pdf"], "vendor": document["vendor"],
            "last_run_id": previous.get("last_run_id") if same else None,
            "selected_package": previous.get("selected_package") if same else None}

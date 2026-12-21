
import sys
from pathlib import Path


PROJECT_PATH = Path(__file__).resolve().parent.parent
DISPATCHER_PATH = PROJECT_PATH / "диспетчер_агент" / "final_version"

sys.path.insert(0, str(DISPATCHER_PATH))

from spans_extractor import extract, _build_spans_from_text
from doc_analyzer import analyze


def process_with_dispatcher(file_path: str) -> dict:
    extraction = extract(file_path)

    if extraction.get("status") in ("unsupported", "corrupted", "error"):
        raise RuntimeError(f"Ошибка извлечения текста: {extraction}")

    text = extraction["text"]
    spans = extraction["spans"]
    analysis = analyze(text)

    return {
        "text": text,
        "spans": spans,
        "document_type": analysis.get("document_type"),
        "fields": analysis.get("fields", {})
    }


def analyze_with_dispatcher(text: str) -> dict:
    analysis = analyze(text)

    return {
        "document_type": analysis.get("document_type"),
        "fields": analysis.get("fields", {})
    }


def build_spans(text: str) -> list:
    return _build_spans_from_text(text)

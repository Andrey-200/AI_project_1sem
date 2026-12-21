
import importlib.util
from pathlib import Path


PROJECT_PATH = Path(__file__).resolve().parent.parent
REPORT_FILE = PROJECT_PATH / "ProjectAIagent" / "main.py"

spec = importlib.util.spec_from_file_location("project_aiagent_main", REPORT_FILE)
report_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report_module)

create_full_report = report_module.create_full_report


def generate_report(document_id: str, document_type: str, text: str, annotation: dict) -> str:
    data = {
        "document_id": document_id,
        "document_type": document_type,
        "text": text,
        "annotation": annotation
    }

    return create_full_report(data)

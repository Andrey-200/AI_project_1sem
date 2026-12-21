
import json
import uuid
from pathlib import Path

from .dispatcher_adapter import process_with_dispatcher, analyze_with_dispatcher, build_spans
from .ocr_adapter import process_with_ocr
from .classification_adapter import process_with_classifier
from .database_adapter import save_with_database
from .links_adapter import process_links
from .report_adapter import generate_report
from .comparison import compare_results


PROJECT_PATH = Path(__file__).resolve().parent.parent
STORAGE_PATH = PROJECT_PATH / "агент_БД" / "Агент_БД" / "court_storage"
PENDING_PATH = Path(__file__).resolve().parent / "pending_ocr"

TEXT_EXTENSIONS = {".txt", ".rtf", ".docx"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def save_pending_ocr(file_path: str, text: str) -> str:
    PENDING_PATH.mkdir(parents=True, exist_ok=True)
    pending_id = str(uuid.uuid4())

    data = {
        "file_path": file_path,
        "text": text
    }

    pending_file = PENDING_PATH / f"{pending_id}.json"
    pending_file.write_text(json.dumps(data, ensure_ascii=False, indent=4), encoding="utf-8")

    return pending_id


def load_pending_ocr(pending_id: str) -> dict:
    pending_file = PENDING_PATH / f"{pending_id}.json"

    if not pending_file.is_file():
        raise FileNotFoundError("Ожидающий подтверждения документ не найден.")

    return json.loads(pending_file.read_text(encoding="utf-8"))


def process_extracted_document(file_path: str, text: str, spans: list, dispatcher_result: dict = None) -> dict:
    if dispatcher_result is None:
        dispatcher_result = analyze_with_dispatcher(text)

    classification_result = process_with_classifier(text)
    discrepancies = compare_results(dispatcher_result, classification_result)

    annotation = {
        "dispatcher": dispatcher_result,
        "classification_agent": classification_result,
        "discrepancies": discrepancies
    }

    dispatcher_type = dispatcher_result.get("document_type")
    classification_type = classification_result.get("document_type")

    if dispatcher_type == classification_type:
        document_type = dispatcher_type
    else:
        document_type = "Не согласован"

    file_path = Path(file_path)
    document_id = file_path.stem

    markup = {
        "document_id": document_id,
        "text": text,
        "spans": spans,
        "annotation": annotation
    }

    database_result = save_with_database(markup, str(file_path), str(STORAGE_PATH))
    links_result = process_links(database_result["meta_path"], str(STORAGE_PATH))

    report = generate_report(document_id, document_type, text, annotation)

    return {
        "document_id": document_id,
        "status": "completed",
        "text": text,
        "spans": spans,
        "annotation": annotation,
        "database_result": database_result,
        "links_result": links_result,
        "report": report
    }


def process_document(file_path: str) -> dict:
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Файл не найден: {file_path}")

    extension = file_path.suffix.lower()

    if extension in TEXT_EXTENSIONS:
        extraction = process_with_dispatcher(str(file_path))

        dispatcher_result = {
            "document_type": extraction["document_type"],
            "fields": extraction["fields"]
        }

        return process_extracted_document(
            str(file_path),
            extraction["text"],
            extraction["spans"],
            dispatcher_result
        )

    if extension in IMAGE_EXTENSIONS:
        extraction = process_with_ocr(str(file_path))

        if extraction["requires_confirmation"]:
            pending_id = save_pending_ocr(str(file_path), extraction["text"])

            return {
                "status": "awaiting_confirmation",
                "pending_id": pending_id,
                "text": extraction["text"],
                "file_path": str(file_path)
            }

        text = extraction["text"]
        spans = build_spans(text)

        return process_extracted_document(str(file_path), text, spans)

    raise ValueError(f"Неподдерживаемый формат файла: {extension}")


def confirm_ocr(pending_id: str, accepted_text: str) -> dict:
    if not isinstance(accepted_text, str) or not accepted_text.strip():
        raise ValueError("Подтверждённый текст не должен быть пустым.")

    pending_file = PENDING_PATH / f"{pending_id}.json"
    pending_data = load_pending_ocr(pending_id)

    file_path = pending_data["file_path"]
    text = accepted_text.strip()
    spans = build_spans(text)

    result = process_extracted_document(file_path, text, spans)

    pending_file.unlink(missing_ok=True)

    return result

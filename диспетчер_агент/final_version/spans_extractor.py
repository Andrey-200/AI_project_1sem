# spans_extractor.py
"""Извлечение текста и спанов слов из документа.

Формат результата:
{
    "text":  "...исходный текст документа...",
    "spans": [[start, end, word, idx], ...],
}
где start/end — смещения слова в text (text[start:end] == word),
idx — порядковый номер токена (0, 1, 2, ...).

Поддержка: .txt, .rtf, .docx (через pandoc/LibreOffice),
изображения (.jpg/.png/.bmp/.tiff) — через EasyOCR.
"""

import shutil
import json
import re
from pathlib import Path

import easyocr
from striprtf.striprtf import rtf_to_text

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
TEXT_EXTS = {".rtf", ".txt"}

_reader = None          # ленивая инициализация: EasyOCR грузится один раз


def get_reader():
    """EasyOCR инициализируется при первом реальном обращении, не при импорте модуля."""
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["ru", "en"], gpu=False)
    return _reader


# ---------- текстовые файлы ----------

def _build_spans_from_text(text: str) -> list:
    """Точные спаны по регэкспу: позиция каждого токена без пробелов.

    В отличие от text.find(...) не может сместиться на повторные вхождения:
    каждый токен берётся ровно там, где он стоит в тексте.
    """
    spans = []
    for idx, m in enumerate(re.finditer(r"\S+", text)):
        spans.append([m.start(), m.end(), m.group(0), idx])
    return spans


def extract_from_text_file(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() == ".rtf":
        text = rtf_to_text(raw)
    else:
        text = raw
    return {"text": text, "spans": _build_spans_from_text(text)}


# ---------- изображения ----------

def extract_from_image(path: Path) -> dict:
    """OCR через EasyOCR. Слова склеиваются пробелом, спаны считаются по этой строке."""
    results = get_reader().readtext(str(path))

    parts, spans, cursor = [], [], 0
    for bbox, word, conf in results:
        word = word.strip()
        if not word:
            continue
        start = cursor if not parts else cursor + 1   # +1 за пробел-разделитель
        end = start + len(word)
        parts.append(word)
        spans.append([start, end, word, len(spans)])
        cursor = end
    return {"text": " ".join(parts), "spans": spans}


# ---------- docx ----------

def extract_from_docx(path: Path) -> dict:
    """Читает docx напрямую через python-docx: параграфы + таблицы."""
    from docx import Document

    doc = Document(str(path))

    parts = [p.text for p in doc.paragraphs if p.text.strip()]

    # текст из таблиц (в судебных документах бывают реквизиты в таблицах)
    for table in doc.tables:
        for row in table.rows:
            row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    text = "\n".join(parts)
    return {"text": text, "spans": _build_spans_from_text(text)}


# ---------- главная точка входа ----------

def extract(path_str: str) -> dict:
    """Определяет тип файла и возвращает {'text': ..., 'spans': [...]}.
    Возвращает dict со status='unsupported'/'error' для нераспознанных/битых файлов."""
    path = Path(path_str)
    suffix = path.suffix.lower()

    try:
        if not path.exists():
            return {"status": "error", "error": "файл не найден"}
        if suffix in TEXT_EXTS:
            return extract_from_text_file(path)
        if suffix == ".docx":
            return extract_from_docx(path)
        if suffix in IMAGE_EXTS:
            if path.stat().st_size == 0:
                return {"status": "corrupted", "reason": "пустой файл"}
            return extract_from_image(path)
        return {"status": "unsupported", "suffix": suffix}
    except Exception as e:
        return {"status": "error", "error": str(e)}


if __name__ == "__main__":
    import sys
    print(json.dumps(extract(sys.argv[1]), ensure_ascii=False, indent=2))

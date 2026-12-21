
import json
import sys
from pathlib import Path

from docx import Document
from PIL import Image


def _rtf_escape(s: str) -> str:
    out = []
    for ch in s:
        if ch in "\\{}":
            out.append("\\" + ch)
        elif ord(ch) > 127:
            code = ord(ch)
            if code > 32767:
                code -= 65536
            out.append(f"\\u{code}?")
        else:
            out.append(ch)
    return "".join(out)


def _rtf_document(text: str) -> str:
    body = "\\par\n".join(_rtf_escape(line) for line in text.splitlines())
    return ("{\\rtf1\\ansi\\deff0\n"
            "{\\fonttbl{\\f0 Times New Roman;}}\n"
            "\\f0\\fs24\n"
            + body + "\n}")


def docx_to_rtf(src: str, dst: str = None) -> dict:
    src, dst = Path(src), Path(dst or src.with_suffix(".rtf"))
    try:
        doc = Document(str(src))
        lines = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                lines.append(" | ".join(cell.text.strip() for cell in row.cells))
        dst.write_text(_rtf_document("\n".join(lines)), encoding="utf-8")
        return {"ok": True, "src": str(src), "dst": str(dst)}
    except Exception as e:
        return {"ok": False, "error": str(e)}




def jpg_to_png(src: str, dst: str = None) -> dict:
    src, dst = Path(src), Path(dst or src.with_suffix(".png"))
    try:
        Image.open(src).save(dst, format="PNG")
        return {"ok": True, "src": str(src), "dst": str(dst)}
    except Exception as e:
        return {"ok": False, "error": str(e)}



def save_result_rtf(result: dict, dst: str) -> dict:
    lines = ["Результат обработки документа", ""]
    if result.get("ok"):
        lines.append(f"Итог: {result.get('summary', '(нет сводки)')}")
        lines.append(f"Шагов выполнено: {result.get('steps')}")
    else:
        lines.append(f"Ошибка: {result.get('error', 'неизвестная ошибка')}")
    dst = Path(dst)
    dst.write_text(_rtf_document("\n".join(lines)), encoding="utf-8")
    return {"ok": True, "dst": str(dst)}



if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python converters.py файл.docx | файл.jpg")
        sys.exit(1)
    f = Path(sys.argv[1])
    if f.suffix.lower() == ".docx":
        print(json.dumps(docx_to_rtf(str(f)), ensure_ascii=False))
    elif f.suffix.lower() in (".jpg", ".jpeg"):
        print(json.dumps(jpg_to_png(str(f)), ensure_ascii=False))
    else:
        print(f"Не знаю, как конвертировать {f.suffix}")

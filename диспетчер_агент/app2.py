# pipeline.py
from pathlib import Path
import io
import subprocess
import tempfile
import time

from PIL import Image
import easyocr
from striprtf.striprtf import rtf_to_text


# конвертеры

def convert_jpg_to_png(src: Path, dst_dir: Path) -> Path:
    dst = dst_dir / (src.stem + ".png")
    with Image.open(src) as im:
        im.convert("RGB").save(dst, format="PNG")
    return dst


def _run(cmd: list[str], timeout: int = 180) -> bool:
    try:
        r = subprocess.run(cmd, capture_output=True, timeout=timeout)
        return r.returncode == 0
    except FileNotFoundError:
        return False


def convert_docx_to_rtf(src: Path, dst_dir: Path) -> Path:
    dst = dst_dir / (src.stem + ".rtf")

    if _run(["pandoc", str(src), "-o", str(dst)]):
        return dst
    if _run(["soffice", "--headless", "--convert-to", "rtf",
             "--outdir", str(dst_dir), str(src)]) and dst.exists():
        return dst
    raise RuntimeError(f"Не удалось конвертировать {src} в RTF: нужен pandoc или LibreOffice")


def convert_docx_to_png(src: Path, dst_dir: Path, dpi: int = 150) -> list[Path]:

    from pdf2image import convert_from_path

    with tempfile.TemporaryDirectory() as tmp:
        if not _run(["soffice", "--headless", "--convert-to", "pdf",
                     "--outdir", tmp, str(src)]):
            raise RuntimeError("Не удалось получить PDF: нужен LibreOffice (soffice)")
        pdf = Path(tmp) / (src.stem + ".pdf")
        pages = convert_from_path(str(pdf), dpi=dpi)

    outs = []
    for i, page in enumerate(pages, 1):
        out = dst_dir / f"{src.stem}_p{i}.png"
        page.save(out, format="PNG")
        outs.append(out)
    return outs



CONVERTERS: dict[str, dict[str, callable]] = {
    ".jpg": {".png": convert_jpg_to_png},
    ".jpeg": {".png": convert_jpg_to_png},
    ".docx": {".rtf": convert_docx_to_rtf, ".png": convert_docx_to_png},
}


def convert(src: Path, target: str, dst_dir: Path):
    src = src.resolve()
    target = target.lower().lstrip(".")
    handler = CONVERTERS.get(src.suffix.lower(), {}).get("." + target)
    if handler is None:
        raise ValueError(f"Нет конвертера {src.suffix} -> .{target}")
    return handler(src, dst_dir)



def run_llm_extraction(path: Path):
    if path.suffix.lower() == ".rtf":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        text = rtf_to_text(raw)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    words = text.split()
    spans = []
    cursor = 0
    for i, w in enumerate(words):
        start = text.find(w, cursor)
        end = start + len(w)
        spans.append([start, end, w, i])
        cursor = end

    return {"text": text, "spans": spans}


reader = easyocr.Reader(["ru", "en"], gpu=False)


def run_ocr(path: Path):
    results = reader.readtext(str(path))

    text_parts = []
    spans = []
    cursor = 0

    for bbox, word, conf in results:
        word = word.strip()
        if not word:
            continue
        start = cursor
        end = cursor + len(word)
        text_parts.append(word)
        spans.append([start, end, word, len(spans)])
        cursor = end + 1

    return {"text": " ".join(text_parts), "spans": spans}


def validate_image(path: Path) -> bool:
    if path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            if im.width <= 0 or im.height <= 0:
                return False
        return True
    except Exception:
        return False


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
TEXT_EXTS = {".rtf", ".txt"}


def dispatch_document(file_path: str):
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix in IMAGE_EXTS:
        if not validate_image(path):
            return {"status": "corrupted", "reason": "image integrity check failed"}
        return run_ocr(path)

    if suffix in TEXT_EXTS:
        return run_llm_extraction(path)

    return {"status": "unsupported", "suffix": suffix}




class DownloadAgent:

    def __init__(self, watch_dir: str | Path, output_dir: str | Path,
                 poll_interval: float = 2.0, stable_time: float = 3.0):
        self.watch_dir = Path(watch_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.poll_interval = poll_interval
        self.stable_time = stable_time
        self._seen: set[Path] = set()
        self._initialize_seen()

    def _initialize_seen(self):
        if self.watch_dir.exists():
            self._seen = {p for p in self.watch_dir.iterdir() if p.is_file()}

    def _is_stable(self, path: Path) -> bool:
        if path.suffix.lower() in {".crdownload", ".part", ".tmp"}:
            return False
        try:
            s1 = path.stat().st_size
            time.sleep(self.stable_time)
            return path.stat().st_size == s1
        except OSError:
            return False

    def handle_file(self, path: Path, target_format: str | None = None) -> dict:
        suffix = path.suffix.lower()
        try:
            if target_format:
                result = convert(path, target_format, self.output_dir)
                return {"status": "converted", "files": [str(p) for p in result] \
                        if isinstance(result, list) else [str(result)]}
            if suffix in IMAGE_EXTS:
                return {"status": "ocr", **run_ocr(path)}
            if suffix in TEXT_EXTS:
                return {"status": "extracted", **run_llm_extraction(path)}
            if suffix == ".docx":

                rtf_path = convert_docx_to_rtf(path, self.output_dir)
                return {"status": "extracted", "source": str(rtf_path),
                        **run_llm_extraction(rtf_path)}
            return {"status": "unsupported", "suffix": suffix}
        except Exception as e:
            return {"status": "error", "error": str(e)}

    def step(self) -> list[dict]:
        reports = []
        if not self.watch_dir.exists():
            return reports
        for p in self.watch_dir.iterdir():
            if not p.is_file() or p in self._seen:
                continue
            if not self._is_stable(p):
                continue
            self._seen.add(p)
            reports.append({"file": p.name, **self.handle_file(p)})
        return reports

    def run_forever(self):
        print(f"Агент следит за {self.watch_dir}")
        while True:
            for report in self.step():
                print(report)
            time.sleep(self.poll_interval)


if __name__ == "__main__":
    agent = DownloadAgent(watch_dir="downloads", output_dir="converted")
    agent.run_forever()

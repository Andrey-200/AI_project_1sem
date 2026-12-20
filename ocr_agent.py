#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from __future__ import annotations

import argparse
import codecs
import json
import logging
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

__all__ = [
    "OCRAgent",
    "ExtractionResult",
    "QualityReport",
    "LineResult",
    "OCRAgentError",
    "UnsupportedFileType",
    "OCRBackendUnavailable",
    "SUPPORTED_SUFFIXES",
    "STATUS_OK",
    "STATUS_WARNING",
    "STATUS_REVIEW",
]

LOGGER = logging.getLogger("ocr_agent")



STATUS_OK = "OK"
STATUS_WARNING = "WARNING"
STATUS_REVIEW = "NEEDS_REVIEW"

SUPPORTED_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"})
SUPPORTED_RTF_SUFFIXES = frozenset({".rtf"})
SUPPORTED_SUFFIXES = SUPPORTED_IMAGE_SUFFIXES | SUPPORTED_RTF_SUFFIXES

DEFAULT_MIN_WORD_ACCURACY = 60.0   
DEFAULT_REVIEW_WORD_ACCURACY = 80.0  
DEFAULT_MIN_WORD_CONFIDENCE = 60.0  

WORD_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+(?:[-\u2010\u2011\u2012\u2013][A-Za-zА-Яа-яЁё]+)*")

GARBAGE_RE = re.compile(
    r"[^0-9A-Za-zА-Яа-яЁё\s.,;:!?()\[\]{}«»\"'<>\u2013\u2014\-/\\|№%+=*_…\n\r\t]"
)


_RU_VOWELS = set("аеёиоуыэюя")
_EN_VOWELS = set("aeiouy")

_SINGLE_LETTER_WORDS = frozenset("авикосуяо" "ai")

_RTF_CHARSETS = {
    0: "cp1252",
    161: "cp1253",
    162: "cp1254",
    163: "cp1258",
    177: "cp1255",
    178: "cp1256",
    186: "cp1257",
    204: "cp1251",
    238: "cp1250",
}




class OCRAgentError(RuntimeError):
    """Базовая ошибка OCR-агента (понятное человеку сообщение)."""


class UnsupportedFileType(OCRAgentError):
    """Расширение файла не поддерживается."""


class OCRBackendUnavailable(OCRAgentError):
    """Выбранный движок распознавания недоступен в текущем окружении."""




@dataclass
class LineResult:
    """Одна распознанная строка и уверенность движка в ней (0..100)."""

    text: str
    confidence: Optional[float] = None


@dataclass
class ExtractedText:
    """Результат извлечения текста из файла (до оценки качества)."""

    text: str
    lines: List[LineResult] = field(default_factory=list)
    backend: str = "text"


@dataclass
class QualityReport:
    """Метрики качества распознавания."""

    total_words: int = 0
    good_words: int = 0
    bad_words: int = 0
    recognition_accuracy: Optional[float] = None
    text_accuracy: float = 0.0
    word_accuracy: float = 0.0
    effective_accuracy: float = 0.0
    noise_ratio: float = 0.0
    garbage_chars: int = 0
    threshold: float = DEFAULT_MIN_WORD_ACCURACY
    status: str = STATUS_REVIEW
    reason: str = ""
    spellcheck: str = "off"
    language_mismatch: bool = False
    cyrillic_share: float = 0.0
    suspicious_words: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "total_words": self.total_words,
            "good_words": self.good_words,
            "bad_words": self.bad_words,
            "recognition_accuracy": self.recognition_accuracy,
            "text_accuracy": round(self.text_accuracy, 1),
            "word_accuracy": round(self.word_accuracy, 1),
            "effective_accuracy": round(self.effective_accuracy, 1),
            "noise_ratio": round(self.noise_ratio, 4),
            "garbage_chars": self.garbage_chars,
            "threshold": self.threshold,
            "status": self.status,
            "reason": self.reason,
            "spellcheck": self.spellcheck,
            "language_mismatch": self.language_mismatch,
            "cyrillic_share": round(self.cyrillic_share, 3),
            "suspicious_words": list(self.suspicious_words),
        }


@dataclass
class ExtractionResult:
    

    source: Path
    text: str
    quality: QualityReport
    backend: str
    elapsed_sec: float
    txt_path: Optional[Path] = None
    requires_confirmation: bool = False
    user_message: str = ""

    @property
    def accepted(self) -> bool:
        
        return not self.requires_confirmation

    def as_dict(self, include_text: bool = False) -> dict:
        data = {
            "source": str(self.source),
            "backend": self.backend,
            "elapsed_sec": round(self.elapsed_sec, 3),
            "txt_path": str(self.txt_path) if self.txt_path else None,
            "accepted": self.accepted,
            "requires_confirmation": self.requires_confirmation,
            "user_message": self.user_message,
            "quality": self.quality.as_dict(),
        }
        if include_text:
            data["text"] = self.text
        return data




class WordValidator:
    

    def __init__(self, extra_ok: Iterable[str] = ()) -> None:
        self._extra_ok = {w.lower() for w in extra_ok}

    def is_plausible(self, token: str) -> bool:
        low = token.lower()
        if low in self._extra_ok:
            return True
        if len(low) == 1:
            return low in _SINGLE_LETTER_WORDS
        if len(low) > 25: 
            return False

        has_cyr = bool(re.search(r"[а-яё]", low))
        has_lat = bool(re.search(r"[a-z]", low))
        if has_cyr and has_lat:  
            return False

        if re.search(r"(.)\1\1", low) and not token.isupper(): 
            return False

        vowels = _RU_VOWELS if has_cyr else _EN_VOWELS
        if not (set(low) & vowels) and not token.isupper():  # «прст»
            return False

        if re.search(r"[^аеёиоуыэюяaeiouy]{7,}", low):  # «взглджк»
            return False

        return True


class Spellchecker:
    """Необязательная проверка орфографии; при недоступности молча отключается."""

    name = "off"
    available = False

    def check(self, text: str) -> Optional[List[Tuple[int, int]]]:
        """Возвращает интервалы (start, end) слов с ошибками или None."""
        return None


class LanguageToolSpellchecker(Spellchecker):
    """Обёртка над LanguageTool: только орфография, без грамматических придирок.

    Грамматические замечания (падежи, стиль) для юридических текстов и фамилий
    дают ложные срабатывания, поэтому в метрику попадают только ошибки
    категории TYPOS / правил SPELLING.
    """

    name = "languagetool"
    available = False

    _CHUNK_LIMIT = 15_000

    def __init__(self, language: str = "ru") -> None:
        self.language = language
        self._tool = None
        self._failed = False

    def _ensure_tool(self):
        if self._tool is not None or self._failed:
            return self._tool
        try:
            import language_tool_python

            self._tool = language_tool_python.LanguageTool(self.language)
            self.available = True
            LOGGER.info("LanguageTool (%s) подключён", self.language)
        except Exception as exc:  # нет Java, нет сети, нет прав на кэш и т.п.
            self._failed = True
            self.available = False
            LOGGER.info("LanguageTool недоступен, остаются структурные метрики: %s", exc)
        return self._tool

    def check(self, text: str) -> Optional[List[Tuple[int, int]]]:
        tool = self._ensure_tool()
        if tool is None:
            return None
        spans: List[Tuple[int, int]] = []
        try:
            for base, chunk in _iter_chunks(text, self._CHUNK_LIMIT):
                for match in tool.check(chunk):
                    if _is_spelling_match(match):
                        spans.append((base + match.offset, base + match.offset + match.error_length))
        except Exception as exc:
            self._failed = True
            self.available = False
            LOGGER.warning("LanguageTool упал во время проверки, отключаю: %s", exc)
            return None
        return spans


def _is_spelling_match(match) -> bool:
    rule = str(getattr(match, "rule_id", "") or "").upper()
    category = str(getattr(match, "category", "") or "").upper()
    if "SPELL" in rule or "MORFOLOGIK" in rule:
        return True
    return "TYPOS" in category


def _iter_chunks(text: str, limit: int) -> Iterator[Tuple[int, str]]:
    """Режет текст на куски по границам строк, сохраняя смещения."""
    start, size = 0, len(text)
    while start < size:
        end = min(size, start + limit)
        if end < size:
            cut = text.rfind("\n", start, end)
            if cut > start + limit // 2:
                end = cut + 1
        yield start, text[start:end]
        start = end


def _language_tool_cache_ready() -> bool:
    """Есть ли уже скачанный LanguageTool, к которому есть доступ.

    Позволяет в режиме ``auto`` не инициировать скачивание ~250 МБ и не падать
    на запрете чтения пользовательского кэша (например, в песочнице).
    """
    try:
        from language_tool_python.download_lt import get_language_tool_download_path

        root = Path(get_language_tool_download_path())
    except Exception:
        return False
    try:
        entries = list(root.iterdir())
    except Exception:
        return False
    for entry in entries:
        jar = entry / "languagetool-server.jar"
        try:
            if entry.is_dir() and jar.exists():
                with open(jar, "rb") as handle:
                    handle.read(4)
                return True
        except Exception:
            return False
    return False




_ANSICPG_RE = re.compile(rb"\\ansicpg(\d+)")
_FCHARSET_RE = re.compile(rb"\\fcharset(\d+)")


def _looks_like_rtf(raw: bytes) -> bool:
    head = raw.lstrip(b"\xef\xbb\xbf \r\n\t")
    return head.startswith(b"{\\rtf")


def _detect_rtf_encoding(raw: bytes) -> Optional[str]:
    """Кодировка из заголовка RTF: \\ansicpgN, иначе \\fcharsetN."""
    head = raw[:8192]
    match = _ANSICPG_RE.search(head)
    if match:
        enc = "cp" + match.group(1).decode("ascii")
        try:
            codecs.lookup(enc)
            return enc
        except LookupError:
            pass
    for charset in _FCHARSET_RE.findall(head):
        enc = _RTF_CHARSETS.get(int(charset))
        if enc:
            return enc
    return None


def _decode_plain_text(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1251", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _text_score(text: str) -> float:
    cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    broken = text.count("\ufffd")
    return cyrillic + latin * 0.05 - broken * 3.0


def extract_rtf(path: Path) -> ExtractedText:
    raw = path.read_bytes()
    if not raw.strip():
        return ExtractedText(text="", backend="rtf")

    if not _looks_like_rtf(raw):
        return ExtractedText(text=normalize_text(_decode_plain_text(raw)), backend="plain")

    try:
        from striprtf.striprtf import rtf_to_text
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise OCRBackendUnavailable(
            "Для чтения .rtf нужен пакет striprtf: pip install striprtf"
        ) from exc

    body = raw.decode("latin-1")
    explicit = _detect_rtf_encoding(raw)
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    candidates += ["cp1251", "utf-8", "cp1252"]

    best: Optional[str] = None
    best_score = float("-inf")
    tried = set()
    for enc in candidates:
        if enc in tried:
            continue
        tried.add(enc)
        try:
            text = rtf_to_text(body, encoding=enc, errors="replace")
        except Exception as exc:  # битый RTF
            LOGGER.debug("rtf_to_text(%s) не сработал: %s", enc, exc)
            continue
        score = _text_score(text)
        if score > best_score:
            best, best_score = text, score

    if best is None:
        raise OCRAgentError(f"Не удалось разобрать RTF-файл: {path}")

    return ExtractedText(text=normalize_text(best), backend="rtf")




def _otsu_threshold(gray) -> int:
    import numpy as np

    hist, _ = np.histogram(gray, bins=256, range=(0, 256))
    hist = hist.astype("float64")
    total = hist.sum()
    if total == 0:
        return 128
    sum_total = float((np.arange(256) * hist).sum())
    weight_bg = 0.0
    sum_bg = 0.0
    best_var = -1.0
    threshold = 128
    for i in range(256):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break
        sum_bg += i * hist[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        var = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if var > best_var:
            best_var = var
            threshold = i
    return threshold


def split_into_lines(image: Image.Image, *, min_line_height: int = 6) -> List[Image.Image]:
    import numpy as np

    gray = image.convert("L")
    arr = np.asarray(gray, dtype="uint8")
    if arr.size == 0:
        return []
    if float(arr.mean()) < 127:  
        arr = 255 - arr

    threshold = _otsu_threshold(arr)
    mask = arr < threshold
    rows = mask.sum(axis=1)
    height, width = mask.shape
    min_ink = max(2, int(width * 0.003))

    bands: List[List[int]] = []
    in_band = False
    start = 0
    for y in range(height):
        ink_enough = rows[y] >= min_ink
        if ink_enough and not in_band:
            in_band, start = True, y
        elif not ink_enough and in_band:
            in_band = False
            bands.append([start, y])
    if in_band:
        bands.append([start, height])

    if not bands:
        return [image]

    merged: List[List[int]] = [bands[0][:]]
    for s, e in bands[1:]:
        ps, pe = merged[-1]
        gap = s - pe
        if gap <= max(2, int((pe - ps) * 0.6)):
            merged[-1][1] = e
        else:
            merged.append([s, e])

    crops: List[Image.Image] = []
    for s, e in merged:
        h = e - s
        if h < min_line_height:
            continue
        if int(mask[s:e].sum()) < 20: 
            continue
        pad_y = max(2, int(h * 0.25))
        pad_x = max(2, int(width * 0.01))
        left = max(0, min(pad_x, width // 2))
        box = (left, max(0, s - pad_y), width - left, min(height, e + pad_y))
        crops.append(image.crop(box))
    return crops or [image]


class OCRBackend:
    """Интерфейс движка распознавания."""

    name = "base"

    def available(self) -> bool:  
        return False

    def recognize(self, image: Image.Image) -> List[LineResult]:  
        raise NotImplementedError


class TesseractBackend(OCRBackend):
    """Tesseract через pytesseract: умеет русский, отдаёт уверенность по словам."""

    name = "tesseract"

    def __init__(self, language: str = "ru", psm: int = 3) -> None:
        self.language = language
        self.psm = psm

    @property
    def tess_languages(self) -> str:
        lang = (self.language or "ru").lower()
        if lang.startswith("ru"):
            return "rus+eng"
        return "eng"

    def available(self) -> bool:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
        except Exception as exc:
            LOGGER.debug("Tesseract недоступен: %s", exc)
            return False
        return True

    def recognize(self, image: Image.Image) -> List[LineResult]:
        try:
            import pytesseract
            from pytesseract import Output
        except ImportError as exc:  # pragma: no cover
            raise OCRBackendUnavailable("Нужен pytesseract: pip install pytesseract") from exc

        try:
            data = pytesseract.image_to_data(
                image,
                lang=self.tess_languages,
                config=f"--oem 3 --psm {self.psm}",
                output_type=Output.DICT,
            )
        except Exception as exc:
            raise OCRBackendUnavailable(
                "Tesseract не смог обработать изображение. Проверьте, что установлен "
                f"бинарник Tesseract и языковой пакет '{self.tess_languages}': {exc}"
            ) from exc

        groups: "dict[tuple, dict]" = {}
        for i, word in enumerate(data.get("text", [])):
            word = (word or "").strip()
            if not word:
                continue
            try:
                conf = float(data["conf"][i])
            except (KeyError, ValueError, TypeError):
                conf = -1.0
            if conf < 0:
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            slot = groups.setdefault(key, {"words": [], "confs": []})
            slot["words"].append(word)
            slot["confs"].append(conf)

        lines: List[LineResult] = []
        for key in sorted(groups):
            slot = groups[key]
            text = " ".join(slot["words"]).strip()
            if not text:
                continue
            conf = sum(slot["confs"]) / len(slot["confs"])
            lines.append(LineResult(text=text, confidence=round(conf, 1)))
        return lines


class TrOCRBackend(OCRBackend):

    name = "trocr"

    def __init__(
        self,
        model_name: str = "microsoft/trocr-base-printed",
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 128,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = max_length
        self._processor = None
        self._model = None
        self._torch = None

    def available(self) -> bool:
        try:
            import torch  
            import transformers 
        except Exception:
            return False
        return True

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        except ImportError as exc:  
            raise OCRBackendUnavailable(
                "Для бэкенда trocr нужны torch и transformers: pip install torch transformers"
            ) from exc

        LOGGER.info("Загружаю TrOCR (%s) на %s", self.model_name, self.device)
        self._torch = torch
        try:
            self._processor = TrOCRProcessor.from_pretrained(self.model_name)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
        except Exception as exc:
            raise OCRBackendUnavailable(
                f"Не удалось загрузить модель {self.model_name}: {exc}\n"
                "Проверьте подключение к интернету (модель скачивается один раз) "
                "или укажите другой --model-name."
            ) from exc
        self._model.to(self.device)
        self._model.eval()


    def recognize(self, image: Image.Image) -> List[LineResult]:
        self._ensure_model()
        torch = self._torch
        crops = split_into_lines(image)
        if not crops:
            return []

        results: List[LineResult] = []
        for start in range(0, len(crops), self.batch_size):
            batch = crops[start : start + self.batch_size]
            inputs = self._processor(images=batch, return_tensors="pt")
            pixel_values = inputs.pixel_values.to(self.device)
            with torch.no_grad():
                generated = self._model.generate(
                    pixel_values,
                    max_length=self.max_length,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                scores = self._model.compute_transition_scores(
                    generated.sequences, generated.scores, normalize_logits=True
                )
            texts = self._processor.batch_decode(generated.sequences, skip_special_tokens=True)
            probs = scores.exp().mean(dim=1).tolist()
            for text, prob in zip(texts, probs):
                text = (text or "").strip()
                if text:
                    results.append(LineResult(text=text, confidence=round(float(prob) * 100.0, 1)))
        return results




def normalize_text(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalize_for_spellcheck(text: str) -> str:
    return text.replace("\u2019", "'")




class OCRAgent:


    def __init__(
        self,
        *,
        min_word_accuracy: float = DEFAULT_MIN_WORD_ACCURACY,
        review_word_accuracy: float = DEFAULT_REVIEW_WORD_ACCURACY,
        language: str = "ru",
        backend: str = "auto",
        use_spellcheck: str = "auto",
        min_word_confidence: float = DEFAULT_MIN_WORD_CONFIDENCE,
        txt_encoding: str = "utf-8",
        model_name: str = "microsoft/trocr-base-printed",
        device: str = "cpu",
        extra_words: Optional[Iterable[str]] = None,
        overwrite: bool = True,
    ) -> None:
        if not 0.0 <= min_word_accuracy <= 100.0:
            raise ValueError("min_word_accuracy должен быть в диапазоне 0..100")
        if review_word_accuracy < min_word_accuracy:
            raise ValueError("review_word_accuracy не может быть меньше min_word_accuracy")
        if backend not in {"auto", "tesseract", "trocr"}:
            raise ValueError("backend должен быть одним из: auto, tesseract, trocr")
        if use_spellcheck not in {"auto", "always", "off"}:
            raise ValueError("use_spellcheck должен быть одним из: auto, always, off")

        self.min_word_accuracy = float(min_word_accuracy)
        self.review_word_accuracy = float(review_word_accuracy)
        self.language = language
        self.backend = backend
        self.min_word_confidence = float(min_word_confidence)
        self.txt_encoding = txt_encoding
        self.model_name = model_name
        self.device = device
        self.overwrite = overwrite

        self._validator = WordValidator(extra_words or ())
        self._spellchecker = self._build_spellchecker(use_spellcheck)
        self._backend_instance: Optional[OCRBackend] = None

    # -- инфраструктура -----------------------------------------------------

    def _build_spellchecker(self, mode: str) -> Spellchecker:
        if mode == "off":
            return Spellchecker()
        checker = LanguageToolSpellchecker(self.language)
        if mode == "always":
            checker._ensure_tool()
            return checker
        # auto: не тянем 250 МБ из сети — используем только уже скачанный LT.
        if not _language_tool_cache_ready():
            LOGGER.info("LanguageTool локально не найден — работают структурные метрики")
            return Spellchecker()
        return checker

    def _resolve_backend(self) -> OCRBackend:
        if self._backend_instance is not None:
            return self._backend_instance

        if self.backend == "tesseract":
            backend: OCRBackend = TesseractBackend(self.language)
            if not backend.available():
                raise OCRBackendUnavailable(self._tesseract_hint())
        elif self.backend == "trocr":
            backend = TrOCRBackend(self.model_name, self.device)
            if not backend.available():
                raise OCRBackendUnavailable(
                    "Бэкенд trocr недоступен: установите torch и transformers "
                    "(pip install torch transformers)."
                )
        else:
            candidate = TesseractBackend(self.language)
            if candidate.available():
                backend = candidate
            else:
                backend = TrOCRBackend(self.model_name, self.device)
                if not backend.available():
                    raise OCRBackendUnavailable(
                        "Не найден ни один движок распознавания.\n"
                        + self._tesseract_hint()
                        + "\nИли установите torch + transformers для резервного бэкенда trocr."
                    )
        LOGGER.info("Движок распознавания: %s", backend.name)
        self._backend_instance = backend
        return backend

    def _tesseract_hint(self) -> str:
        return (
            "Tesseract не найден. Установите его и языковой пакет:\n"
            "  Windows: https://github.com/UB-Mannheim/tesseract/wiki (отметьте Russian)\n"
            "  Linux:   sudo apt install tesseract-ocr tesseract-ocr-rus\n"
            "и Python-обёртку: pip install pytesseract"
        )


    def extract(self, path: Path) -> ExtractedText:
        path = Path(path)
        suffix = path.suffix.lower()

        if suffix in SUPPORTED_RTF_SUFFIXES:
            return extract_rtf(path)
        if suffix in SUPPORTED_IMAGE_SUFFIXES:
            return self._extract_image(path)

        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise UnsupportedFileType(
            f"Формат «{suffix or 'без расширения'}» не поддерживается. Доступны: {supported}."
        )

    def _extract_image(self, path: Path) -> ExtractedText:
        try:
            with Image.open(path) as image:
                image.load()
                rgb = image.convert("RGB")
        except UnidentifiedImageError as exc:
            raise OCRAgentError(f"Файл не похож на изображение: {path.name}") from exc
        except OSError as exc:
            raise OCRAgentError(f"Не удалось открыть изображение {path.name}: {exc}") from exc

        backend = self._resolve_backend()
        lines = backend.recognize(rgb)
        lines = [line for line in lines if line.text and line.text.strip()]
        text = "\n".join(line.text for line in lines)
        return ExtractedText(text=normalize_text(text), lines=lines, backend=backend.name)


    def evaluate(self, text: str, extracted: Optional[ExtractedText] = None) -> QualityReport:
        text = text or ""
        tokens = [(m.start(), m.end(), m.group()) for m in WORD_RE.finditer(text)]
        total = len(tokens)
        garbage = len(GARBAGE_RE.findall(text))
        noise_ratio = garbage / max(1, len(text))

        if total == 0:
            return QualityReport(
                total_words=0,
                noise_ratio=noise_ratio,
                garbage_chars=garbage,
                threshold=self.min_word_accuracy,
                status=STATUS_REVIEW,
                reason="Текст не распознан: в файле не найдено ни одного слова.",
                spellcheck=self._spellchecker.name,
            )

        bad = {i for i, (_, _, word) in enumerate(tokens) if not self._validator.is_plausible(word)}

        spans = None
        if self._spellchecker.available or isinstance(self._spellchecker, LanguageToolSpellchecker):
            spans = self._spellchecker.check(_normalize_for_spellcheck(text))
        if spans:
            cursor = 0
            for span_start, span_end in spans:
                while cursor < total and tokens[cursor][1] <= span_start:
                    cursor += 1
                idx = cursor
                while idx < total and tokens[idx][0] < span_end:
                    bad.add(idx)
                    idx += 1

        good = total - len(bad)
        text_accuracy = 100.0 * good / total
        recognition = self._recognition_accuracy(extracted)

        word_accuracy = text_accuracy if recognition is None else recognition
        base = text_accuracy if recognition is None else min(recognition, text_accuracy)
        noise_factor = max(0.0, 1.0 - min(1.0, noise_ratio * 3.0))
        effective = base * noise_factor

        language_mismatch, cyrillic_share = self._check_language(text, extracted)
        if language_mismatch:
            # Латиница вместо кириллицы — это не «частичные ошибки», а провал движка.
            effective = min(effective, 30.0)

        if language_mismatch:
            status = STATUS_REVIEW
            reason = (
                "Текст распознан не в той письменности (латиница вместо кириллицы) — "
                "движок не поддерживает язык документа. Нужен Tesseract с языком rus "
                "или подтверждение текста пользователем."
            )
        elif effective >= self.review_word_accuracy:
            status = STATUS_OK
            reason = "Текст распознан уверенно."
        elif effective >= self.min_word_accuracy:
            status = STATUS_WARNING
            reason = "Качество приемлемое, но часть слов распознана с ошибками — текст стоит просмотреть."
        else:
            status = STATUS_REVIEW
            reason = (
                f"Корректно считано {effective:.1f}% слов при пороге "
                f"{self.min_word_accuracy:.0f}% — вероятно, отправлен неподходящий файл."
            )

        suspicious = self._collect_suspicious(tokens, bad)

        return QualityReport(
            total_words=total,
            good_words=good,
            bad_words=len(bad),
            recognition_accuracy=None if recognition is None else round(recognition, 1),
            text_accuracy=text_accuracy,
            word_accuracy=word_accuracy,
            effective_accuracy=effective,
            noise_ratio=noise_ratio,
            garbage_chars=garbage,
            threshold=self.min_word_accuracy,
            status=status,
            reason=reason,
            spellcheck=self._spellchecker.name,
            language_mismatch=language_mismatch,
            cyrillic_share=cyrillic_share,
            suspicious_words=suspicious,
        )

    def _check_language(
        self, text: str, extracted: Optional[ExtractedText]
    ) -> "Tuple[bool, float]":
        cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
        latin = len(re.findall(r"[A-Za-z]", text))
        letters = cyrillic + latin
        share = cyrillic / letters if letters else 0.0

        is_ocr = bool(extracted is not None and extracted.lines)
        if not is_ocr or letters < 20:
            return False, share

        lang = (self.language or "").lower()
        if lang.startswith("ru"):
            return share < 0.15, share
        if lang.startswith("en"):
            return share > 0.85, share
        return False, share


    def _recognition_accuracy(self, extracted: Optional[ExtractedText]) -> Optional[float]:
        if not extracted or not extracted.lines:
            return None
        total = 0
        confident = 0
        has_confidence = False
        for line in extracted.lines:
            if line.confidence is None:
                continue
            has_confidence = True
            words = WORD_RE.findall(line.text)
            if not words:
                continue
            total += len(words)
            if line.confidence >= self.min_word_confidence:
                confident += len(words)
        if not has_confidence or total == 0:
            return None
        return 100.0 * confident / total

    @staticmethod
    def _collect_suspicious(tokens, bad: Iterable[int]) -> List[str]:
        seen: "dict[str, int]" = {}
        for idx in bad:
            word = tokens[idx][2].lower()
            seen[word] = seen.get(word, 0) + 1
        ordered = sorted(seen.items(), key=lambda kv: (-kv[1], kv[0]))
        return [word for word, _ in ordered[:10]]

    # -- сохранение ---------------------------------------------------------

    def save_txt(self, text: str, source: Path, output_dir: Optional[Path] = None) -> Path:
        source = Path(source)
        out_dir = Path(output_dir) if output_dir else source.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f"{source.stem}.txt"
        if target.exists() and not self.overwrite:
            counter = 1
            while True:
                candidate = out_dir / f"{source.stem}_{counter}.txt"
                if not candidate.exists():
                    target = candidate
                    break
                counter += 1
        target.write_text(text.rstrip() + "\n", encoding=self.txt_encoding)
        return target

    def save_report(self, result: ExtractionResult, path: Optional[Path] = None) -> Path:
        target = Path(path) if path else (
            (result.txt_path.with_suffix(".quality.json")) if result.txt_path
            else result.source.with_suffix(".quality.json")
        )
        target.write_text(
            json.dumps(result.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return target


    def process(
        self,
        path: "str | Path",
        *,
        output_dir: Optional["str | Path"] = None,
        write_txt: bool = True,
    ) -> ExtractionResult:
        started = time.perf_counter()
        source = Path(path)

        if not source.exists():
            raise OCRAgentError(f"Файл не найден: {source}")
        if source.is_dir():
            raise OCRAgentError(f"Ожидался файл, а не каталог: {source}")

        try:
            extracted = self.extract(source)
        except OSError as exc:
            raise OCRAgentError(f"Не удалось прочитать файл {source.name}: {exc}") from exc

        text = normalize_text(extracted.text)
        quality = self.evaluate(text, extracted)
        elapsed = time.perf_counter() - started

        txt_path: Optional[Path] = None
        if write_txt:
            try:
                txt_path = self.save_txt(text, source, Path(output_dir) if output_dir else None)
            except OSError as exc:
                raise OCRAgentError(f"Не удалось сохранить .txt для {source.name}: {exc}") from exc

        result = ExtractionResult(
            source=source,
            text=text,
            quality=quality,
            backend=extracted.backend,
            elapsed_sec=elapsed,
            txt_path=txt_path,
        )
        if quality.status == STATUS_REVIEW:
            result.requires_confirmation = True
            result.user_message = self._review_message(result)
            LOGGER.warning(
                "%s: %.1f%% успешных слов (< %.0f%%) — требуется подтверждение",
                source.name,
                quality.effective_accuracy,
                self.min_word_accuracy,
            )
        return result

    def process_directory(
        self,
        directory: "str | Path",
        *,
        recursive: bool = False,
        output_dir: Optional["str | Path"] = None,
        write_txt: bool = True,
    ) -> List[ExtractionResult]:
        root = Path(directory)
        if not root.is_dir():
            raise OCRAgentError(f"Каталог не найден: {root}")
        pattern = "**/*" if recursive else "*"
        results: List[ExtractionResult] = []
        for candidate in sorted(root.glob(pattern)):
            if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
                results.append(self.process(candidate, output_dir=output_dir, write_txt=write_txt))
        return results

    # -- фидбек -------------------------------------------------------------

    def _review_message(self, result: ExtractionResult) -> str:
        quality = result.quality
        target = str(result.txt_path) if result.txt_path else "—"
        if quality.total_words == 0:
            headline = (
                f"⚠️ Файл «{result.source.name}» не удалось распознать: текст не найден.\n"
                "Похоже, отправлен неподходящий файл — пустая страница, изображение без текста "
                "или повреждённый документ."
            )
        elif quality.language_mismatch:
            if (self.language or "").lower().startswith("ru"):
                expected, got = "кириллицы", "латиница"
            else:
                expected, got = "латиницы", "кириллица"
            headline = (
                f"⚠️ Файл «{result.source.name}» распознан не в той письменности: "
                f"вместо {expected} получена {got} из похожих символов.\n"
                "Похоже, отправлен неподходящий файл или движок не поддерживает язык документа "
                "(резервный TrOCR понимает только английский печатный текст)."
            )
        else:
            headline = (
                f"⚠️ Файл «{result.source.name}» распознан плохо: корректно считано "
                f"{quality.effective_accuracy:.1f}% слов (минимальный порог — "
                f"{self.min_word_accuracy:.0f}%).\n"
                "Похоже, отправлен неподходящий файл: скан слишком низкого качества, "
                "страница перекошена или засвечена, текст рукописный либо язык документа "
                "не поддерживается."
            )

        return "\n".join(
            [
                headline,
                "",
                f"Всего слов: {quality.total_words}, из них сомнительных: {quality.bad_words}.",
                "",
                "Что делать:",
                f"  1. Проверить и подтвердить распознанный текст вручную: {target}",
                "  2. Либо отправить файл заново — .rtf (точный текст без распознавания) "
                "или .png со сканом не ниже 300 dpi, без наклона, теней и обрезанных полей.",
            ]
        )




def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ocr_agent",
        description="Распознаёт документы .rtf/.png в .txt и оценивает качество распознавания.",
    )
    parser.add_argument("inputs", nargs="+", help="Файлы или каталоги для обработки")
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_MIN_WORD_ACCURACY,
        help="Минимальный процент успешно распознанных слов (по умолчанию 60)",
    )
    parser.add_argument(
        "--review-threshold",
        type=float,
        default=DEFAULT_REVIEW_WORD_ACCURACY,
        help="Порог уверенного распознавания, выше которого статус OK (по умолчанию 80)",
    )
    parser.add_argument("--out-dir", default=None, help="Каталог для .txt (по умолчанию рядом с файлом)")
    parser.add_argument(
        "--backend", choices=["auto", "tesseract", "trocr"], default="auto", help="Движок распознавания"
    )
    parser.add_argument("--language", default="ru", help="Язык документа (по умолчанию ru)")
    parser.add_argument(
        "--spellcheck",
        choices=["auto", "always", "off"],
        default="auto",
        help="Проверка орфографии LanguageTool: auto — если уже установлен, off — не использовать",
    )
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_WORD_CONFIDENCE,
                        help="Порог уверенности движка для слова (по умолчанию 60)")
    parser.add_argument(
        "--model-name",
        default="microsoft/trocr-base-printed",
        help="Модель для бэкенда trocr (по умолчанию microsoft/trocr-base-printed)",
    )
    parser.add_argument("--device", default="cpu", help="Устройство для trocr: cpu или cuda")

    parser.add_argument("--recursive", action="store_true", help="Обходить каталоги рекурсивно")
    parser.add_argument("--no-txt", action="store_true", help="Только оценить, .txt не писать")
    parser.add_argument("--report", action="store_true", help="Сохранить JSON-отчёт рядом с .txt")
    parser.add_argument("--json", action="store_true", help="Вывести отчёт в JSON вместо текста")
    parser.add_argument("--quiet", action="store_true", help="Не печатать прогресс")
    parser.add_argument("--verbose", action="store_true", help="Подробный лог")
    return parser


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _collect_inputs(inputs: Sequence[str], recursive: bool) -> List[Path]:
    files: List[Path] = []
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            files.extend(
                sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES)
            )
        else:
            files.append(path)
    return files


def main(argv: Optional[Sequence[str]] = None) -> int:
    _configure_stdio()
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    if args.quiet and not args.verbose:
        logging.getLogger().setLevel(logging.ERROR)

    try:
        agent = OCRAgent(
            min_word_accuracy=args.threshold,
            review_word_accuracy=args.review_threshold,
            language=args.language,
            backend=args.backend,
            use_spellcheck=args.spellcheck,
            min_word_confidence=args.min_confidence,
            model_name=args.model_name,
            device=args.device,
        )
    except ValueError as exc:
        print(f"Ошибка параметров: {exc}", file=sys.stderr)
        return 2

    files = _collect_inputs(args.inputs, args.recursive)
    if not files:
        print("Не найдено ни одного файла .rtf/.png для обработки.", file=sys.stderr)
        return 2

    reports = []
    failed = 0
    needs_review = 0

    for path in files:
        try:
            result = agent.process(
                path,
                output_dir=args.out_dir,
                write_txt=not args.no_txt,
            )
        except OCRAgentError as exc:
            failed += 1
            if args.json:
                reports.append({"source": str(path), "error": str(exc)})
            else:
                print(f"✖ {path.name}: {exc}", file=sys.stderr)
            continue

        if args.report:
            agent.save_report(result)

        if result.requires_confirmation:
            needs_review += 1

        if args.json:
            reports.append(result.as_dict())
        else:
            print(f"● {path.name}")
            print(f"  движок: {result.backend}; слов: {result.quality.total_words}; "
                  f"успешно: {result.quality.effective_accuracy:.1f}% ({result.quality.status})")
            if result.txt_path:
                print(f"  текст: {result.txt_path}")
            if result.requires_confirmation:
                print()
                print(result.user_message)
                print()
            elif result.quality.status == STATUS_WARNING:
                print(f"  ⚠ {result.quality.reason}")

    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))

    if failed:
        return 2
    if needs_review:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

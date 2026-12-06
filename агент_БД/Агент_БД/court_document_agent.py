"""
CourtDocumentAgent — агент, который принимает судебный документ вместе с его
разметкой и кладёт файл в нужную папку хранилища.

Один класс, одна точка входа:  agent.process(markup, document) -> dict

Вход:   markup   — dict (JSON) с полями разметки, например
                   {"Тип документа": "Решение суда", "Номер дела": "2-1490/2017", ...}
        document — сам документ в любом формате: путь к файлу или bytes
Работа: LLM (Groq, OpenAI-совместимый API, модель скачивать не нужно) опирается ТОЛЬКО на
        разметку: определяет классификацию по рубрикатору sudact.ru. Сам документ LLM не
        видит и не читается — агент лишь копирует файл в нужную папку.
Выход:  <storage>/<Ветвь суда>/<Категория дел>/<Вид документа>/
            <номер дела>_<дата>_<хэш>.<расширение>        — сам документ (копия)
            <номер дела>_<дата>_<хэш>.meta.json            — классификация, поля, исходная разметка
        и словарь {"status": "saved" | "skipped", "document_path": ..., "meta_path": ..., ...}

Интеграция в общий проект:
    from court_document_agent import CourtDocumentAgent
    agent = CourtDocumentAgent(storage_dir="court_storage")
    result = agent.process(markup, "path/to/document.rtf")

Настройки (переменные окружения или аргументы конструктора):
    GROQ_API_KEY (или LLM_API_KEY) — ключ API
    LLM_MODEL     — модель, по умолчанию openai/gpt-oss-120b
    LLM_BASE_URL  — адрес API, по умолчанию Groq
"""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import date
from pathlib import Path


class CourtDocumentAgent:
    # ------------------------------------------------------------------
    # Настройки
    # ------------------------------------------------------------------
    name = "court_document_agent"
    description = "Раскладывает судебный документ по папкам по классификации sudact.ru"

    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "openai/gpt-oss-120b"
    MAX_STEPS = 4            # попыток модели (первая + исправления после ошибок валидации)

    # ------------------------------------------------------------------
    # Классификация по sudact.ru
    #
    # Ветви судов — разделы главной страницы sudact.ru. Категории дел — раздел
    # «Судебная практика» (гражданские, административные, уголовные дела) плюс метка
    # «Административные правонарушения» из выдачи и «Экономические споры» для арбитража.
    # Подрубрики гражданских дел — рубрики sudact.ru. Отдельного фильтра по виду
    # документа на сайте нет, поэтому виды взяты из самих документов.
    #
    # Вложенность папок задаётся PATH_LEVELS: можно убрать, добавить или переставить уровни
    # (доступные поля: court_branch, category, subcategory, doc_type, instance).
    # ------------------------------------------------------------------
    PATH_LEVELS = ("court_branch", "category", "doc_type")

    COURT_BRANCHES = ["Верховный суд РФ", "Суды общей юрисдикции", "Арбитражные суды",
                      "Мировые судьи", "Иное"]
    CATEGORIES = ["Гражданские дела", "Административные дела", "Административные правонарушения",
                  "Уголовные дела", "Экономические споры", "Прочее"]
    CIVIL_SUBCATEGORIES = ["Трудовые споры", "Семейные дела", "Гражданский кодекс (договоры, обязательства)",
                           "Жилищные споры и ЖКХ", "Социальное обеспечение", "Иное"]
    DOC_TYPES = ["Решение", "Определение", "Постановление", "Приговор", "Иной документ"]
    INSTANCES = ["Первая инстанция", "Апелляция", "Кассация", "Надзор", "Пересмотр", "Не определена"]
    OUTCOMES = ["Удовлетворено", "Частично удовлетворено", "Отказано", "Виновен / признан виновным",
                "Оправдан / прекращено", "Оставлено без изменения", "Отменено / изменено",
                "Возвращено / направлено на новое рассмотрение", "Без рассмотрения по существу",
                "Не установлен"]

    DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

    SYSTEM_PROMPT = (
        "Ты — агент приёма судебных документов. Тебе дают JSON с полями разметки одного "
        "судебного документа (названия полей могут быть разными). Это единственный источник данных: "
        "самого документа у тебя нет. Верни ТОЛЬКО один JSON-объект (без пояснений и без markdown) "
        "по схеме, которая приведена ниже, с данными в нормализованном виде.\n"
        "Правила:\n"
        "- Используй только то, что есть во входных данных. Ничего не выдумывай: если данных нет, "
        "не передавай поле.\n"
        "- court_branch: 'Верховный суд РФ' — только сам Верховный Суд Российской Федерации; "
        "верховные суды республик, краевые, областные, районные, городские суды — "
        "'Суды общей юрисдикции'; мировой судья / судебный участок — 'Мировые судьи'; "
        "арбитражный суд — 'Арбитражные суды'.\n"
        "- category: приговор — 'Уголовные дела'; постановление по делу об административном "
        "правонарушении (КоАП РФ) — 'Административные правонарушения'; споры по КАС РФ — "
        "'Административные дела'; споры арбитражных судов — 'Экономические споры'.\n"
        "- category, doc_type и остальные перечни выбирай строго из допустимых значений.\n"
        "- Даты — формат YYYY-MM-DD ('30 июня 2017 года' -> 2017-06-30).\n"
        "- Имена и обезличенные обозначения (ФИО1, Т.Е.В.) оставляй как в источнике.\n"
        "- Каждого участника (истец, ответчик, подсудимый, защитник, прокурор и т.д.) "
        "клади в participants с его ролью.\n"
        "- Всё, что не подошло ни в одно поле (вид наказания, размер штрафа, контекст дела и т.п.), "
        "положи в extra как пары ключ-значение с исходными названиями полей.\n"
        "- Поле с примечанием о данных (расхождения, неточности источника) передай в data_notes дословно.\n"
        "- Если тебе сообщили об ошибке, верни исправленный JSON-объект целиком."
    )

    def _build_schema(self):
        s = {"type": "string"}
        str_list = {"type": "array", "items": s}
        named = {"type": "object",
                 "properties": {"name": s, "role": s, "details": s},
                 "required": ["name"]}
        props = {
            "court_branch": {"type": "string", "enum": self.COURT_BRANCHES,
                             "description": "Ветвь судебной системы (разделы sudact.ru)"},
            "category": {"type": "string", "enum": self.CATEGORIES,
                         "description": "Категория дел по классификации sudact.ru"},
            "doc_type": {"type": "string", "enum": self.DOC_TYPES, "description": "Вид документа"},
            "doc_subtype": {"type": "string", "description": "Уточнение вида, например 'Апелляционное определение'"},
            "subcategory": {"type": "string", "enum": self.CIVIL_SUBCATEGORIES,
                            "description": "Только для гражданских дел: рубрика sudact.ru"},
            "instance": {"type": "string", "enum": self.INSTANCES},
            "case_numbers": {**str_list, "description": "Номера дел (может быть несколько)"},
            "doc_date": {"type": "string", "description": "Дата документа, YYYY-MM-DD"},
            "court": {"type": "string", "description": "Полное название суда"},
            "place": {"type": "string", "description": "Место рассмотрения"},
            "judges": {"type": "array", "items": named,
                       "description": "Судьи: name, role (председательствующий, член коллегии...)"},
            "participants": {"type": "array", "items": named,
                             "description": "Участники и их роли (истец, ответчик, прокурор...)"},
            "subject": {"type": "string", "description": "Предмет спора / суть дела / преступление"},
            "articles": {**str_list, "description": "Упомянутые статьи законов"},
            "outcome": {"type": "string", "enum": self.OUTCOMES},
            "outcome_text": {"type": "string", "description": "Итог своими словами по разметке"},
            "extra": {"type": "object", "description": "Остальные поля разметки как есть",
                      "additionalProperties": {"type": "string"}},
            "data_notes": {"type": "string", "description": "Примечание о данных, дословно"},
        }
        return {"type": "object", "properties": props,
                "required": ["court_branch", "category", "doc_type", "case_numbers", "court"]}

    # ------------------------------------------------------------------
    # Инициализация
    # ------------------------------------------------------------------
    def __init__(self, storage_dir="court_storage", client=None, model=None, api_key=None, base_url=None):
        self.storage = Path(storage_dir)
        self.storage.mkdir(parents=True, exist_ok=True)
        self.schema = self._build_schema()
        self.model = model or os.environ.get("LLM_MODEL", self.DEFAULT_MODEL)
        if client is None:
            from openai import OpenAI  # Groq совместим с OpenAI SDK
            key = api_key or os.environ.get("GROQ_API_KEY") or os.environ.get("LLM_API_KEY")
            if not key:
                raise RuntimeError("Задай GROQ_API_KEY (ключ из console.groq.com)")
            client = OpenAI(base_url=base_url or os.environ.get("LLM_BASE_URL", self.DEFAULT_BASE_URL),
                            api_key=key)
        self.client = client

    # ------------------------------------------------------------------
    # Публичный интерфейс
    # ------------------------------------------------------------------
    def process(self, markup: dict, document=None, filename: str = None) -> dict:
        """
        markup   — поля разметки (dict);
        document — путь к файлу документа (str/Path) или его содержимое (bytes);
        filename — имя файла, нужно только если document передан как bytes.
        """
        if not isinstance(markup, dict) or not markup:
            raise ValueError("markup должен быть непустым словарём")
        data, name = self._load_document(document, filename)

        digest = self._hash(markup, data)
        existing = next(self.storage.rglob(f"*_{digest}.meta.json"), None)
        if existing:  # этот документ с этой разметкой уже в хранилище — LLM не вызываем
            return {"status": "skipped", "meta_path": str(existing)}

        user_text = "Поля разметки документа:\n```json\n" + json.dumps(markup, ensure_ascii=False, indent=2) + "\n```"
        system = (self.SYSTEM_PROMPT + "\n\nСхема ответа (JSON Schema):\n"
                  + json.dumps(self.schema, ensure_ascii=False))
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_text}]
        last_error = None

        for attempt in range(self.MAX_STEPS):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    response_format={"type": "json_object"},  # сервер гарантирует валидный JSON
                    temperature=0 if attempt == 0 else 0.3)   # на повторе чуть «встряхиваем» модель
            except Exception as e:
                if getattr(e, "status_code", None) == 400:    # сервер отклонил ответ модели — пробуем снова
                    last_error = e
                    continue
                raise
            content = resp.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            try:
                record = self._validate(json.loads(content))
                paths = self._save(record, markup, data, name, digest)
                return {"status": "saved", **paths,
                        "folder": str(Path(paths["meta_path"]).parent.relative_to(self.storage)),
                        "court_branch": record["court_branch"], "category": record["category"],
                        "doc_type": record["doc_type"], "case_numbers": record["case_numbers"]}
            except ValueError as e:  # включая json.JSONDecodeError
                # возвращаем ошибку модели, чтобы она исправила ответ
                last_error = e
                messages.append({"role": "user",
                                 "content": f"Ошибка: {e}. Верни исправленный JSON-объект целиком."})

        raise RuntimeError(f"Не удалось получить корректные данные за {self.MAX_STEPS} попытки. "
                           f"Последняя ошибка: {last_error}")

    def process_file(self, markup_json_path, document_path=None) -> dict:
        with open(markup_json_path, encoding="utf-8") as f:
            return self.process(json.load(f), document_path)

    __call__ = process  # удобно вызывать агента как функцию при объединении агентов

    # ------------------------------------------------------------------
    # Приём файла документа (содержимое не читается, только копируется)
    # ------------------------------------------------------------------
    @staticmethod
    def _load_document(document, filename):
        if document is None:
            return None, None
        if isinstance(document, (bytes, bytearray)):
            if not filename:
                raise ValueError("Для document=bytes укажи filename (нужно расширение файла)")
            return bytes(document), Path(filename).name
        path = Path(document)
        if not path.is_file():
            raise FileNotFoundError(f"Файл документа не найден: {path}")
        return path.read_bytes(), path.name

    # ------------------------------------------------------------------
    # Проверка и сохранение
    # ------------------------------------------------------------------
    @staticmethod
    def _hash(markup: dict, data) -> str:
        h = hashlib.sha256(json.dumps(markup, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        if data:
            h.update(data)
        return h.hexdigest()[:12]

    def _validate(self, a: dict) -> dict:
        if not isinstance(a, dict):
            raise ValueError("ответ должен быть JSON-объектом")
        for field, allowed in (("court_branch", self.COURT_BRANCHES), ("category", self.CATEGORIES),
                               ("doc_type", self.DOC_TYPES)):
            if a.get(field) not in allowed:
                raise ValueError(f"{field}='{a.get(field)}' недопустимо. Допустимо: {allowed}")
        for field, allowed in (("instance", self.INSTANCES), ("outcome", self.OUTCOMES),
                               ("subcategory", self.CIVIL_SUBCATEGORIES)):
            if a.get(field) not in (None, "") and a[field] not in allowed:
                raise ValueError(f"{field}='{a[field]}' недопустимо. Допустимо: {allowed}")

        cases = a.get("case_numbers")
        if not isinstance(cases, list) or not [c for c in cases if str(c).strip()]:
            raise ValueError("case_numbers должен быть непустым списком строк")
        if not str(a.get("court", "")).strip():
            raise ValueError("court обязателен")

        d = a.get("doc_date")
        if d not in (None, ""):
            if not self.DATE_RE.match(str(d)):
                raise ValueError(f"doc_date='{d}' должен быть в формате YYYY-MM-DD")
            try:
                date.fromisoformat(d)
            except ValueError:
                raise ValueError(f"doc_date='{d}' — несуществующая дата")

        record = {k: v for k, v in a.items() if v not in (None, "", [], {})}
        record["case_numbers"] = [str(c).strip() for c in cases if str(c).strip()]
        return record

    @staticmethod
    def _safe(text: str, limit: int = 60) -> str:
        """Имя файла/папки: буквы, цифры, пробел . _ -  (остальное заменяем)."""
        s = re.sub(r"[^\w .\-]", "_", str(text), flags=re.UNICODE).strip(" ._")
        return s[:limit] or "без_названия"

    @staticmethod
    def _atomic_write(target: Path, writer):
        """Пишет через временный файл, чтобы в хранилище не оставалось недописанных файлов."""
        fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".tmp")
        os.close(fd)
        try:
            writer(Path(tmp))
            os.replace(tmp, target)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _save(self, record, markup, data, name, digest) -> dict:
        folder = self.storage
        for level in self.PATH_LEVELS:
            folder = folder / self._safe(record.get(level, "Не указано"))
        folder.mkdir(parents=True, exist_ok=True)

        stem = "_".join([self._safe(record["case_numbers"][0], 40), record.get("doc_date", "без_даты"), digest])
        meta_path = folder / f"{stem}.meta.json"
        doc_path = None

        if data is not None:
            ext = Path(name).suffix.lower() or ".bin"
            doc_path = folder / f"{stem}{ext}"
            self._atomic_write(doc_path, lambda p: p.write_bytes(data))

        meta = {
            "classification": {k: record[k] for k in ("court_branch", "category", "subcategory",
                                                       "doc_type", "doc_subtype", "instance") if k in record},
            "document": {k: v for k, v in record.items()
                         if k not in ("court_branch", "category", "subcategory", "doc_type",
                                      "doc_subtype", "instance")},
            "source_file": ({"original_name": name, "stored_name": doc_path.name, "size": len(data),
                             "sha256": hashlib.sha256(data).hexdigest()} if doc_path else None),
            "source_markup": markup,  # исходная разметка сохраняется целиком, ничего не теряется
            "model": self.model,
        }
        try:
            # meta пишем последней: по ней агент узнаёт, что документ уже принят
            self._atomic_write(meta_path, lambda p: p.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"))
        except Exception:
            if doc_path and doc_path.exists():
                doc_path.unlink()
            raise
        return {"document_path": str(doc_path) if doc_path else None, "meta_path": str(meta_path)}


def main():
    ap = argparse.ArgumentParser(description="Раскладка судебного документа по папкам хранилища")
    ap.add_argument("--markup", required=True, help="JSON с полями разметки")
    ap.add_argument("--document", help="файл документа (любой формат)")
    ap.add_argument("--storage", default="court_storage", help="корневая папка хранилища")
    args = ap.parse_args()
    try:
        agent = CourtDocumentAgent(storage_dir=args.storage)
    except RuntimeError as e:
        sys.exit(str(e))
    print(json.dumps(agent.process_file(args.markup, args.document), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

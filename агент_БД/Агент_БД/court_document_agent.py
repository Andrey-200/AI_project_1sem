"""
CourtDocumentAgent — раскладывает судебный документ по папкам хранилища.

Что делает агент, по шагам:
    1. Получает разметку документа (dict) и путь к файлу документа.
    2. Отправляет разметку в LLM (Groq). LLM возвращает классификацию:
       ветвь суда, категорию дел, вид документа, номер дела и т.д.
       Сам документ LLM не видит — файл только копируется.
    3. Проверяет ответ LLM. Если есть ошибка — просит LLM исправить (до 4 попыток).
    4. Копирует документ в папку:
           <хранилище>/<Ветвь суда>/<Категория дел>/<Вид документа>/
       с именем:  ВИД_ДОКУМЕНТА_номер дела.расширение   (например Решение_2-1490_2017.rtf)
       Рядом кладёт файл с метаданными:  Решение_2-1490_2017.meta.json
       Если файл с таким именем уже есть — он перезаписывается.

Использование:
    from court_document_agent import CourtDocumentAgent
    agent = CourtDocumentAgent(storage_dir="court_storage")
    result = agent.process(markup, "path/to/document.rtf")

Настройки (переменные окружения):
    GROQ_API_KEY — ключ API (обязательно)
    LLM_MODEL    — модель, по умолчанию openai/gpt-oss-120b
    LLM_BASE_URL — адрес API, по умолчанию Groq
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path


# ----------------------------------------------------------------------
# Справочники: допустимые значения классификации (по sudact.ru)
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Схема ответа, которую должна вернуть LLM
# ----------------------------------------------------------------------
_TEXT = {"type": "string"}
_PERSON = {"type": "object", "properties": {"name": _TEXT, "role": _TEXT, "details": _TEXT},
           "required": ["name"]}

RESPONSE_SCHEMA = {
    "type": "object",
    "required": ["court_branch", "category", "doc_type", "case_numbers", "court"],
    "properties": {
        "court_branch": {"type": "string", "enum": COURT_BRANCHES, "description": "Ветвь судебной системы"},
        "category": {"type": "string", "enum": CATEGORIES, "description": "Категория дел"},
        "doc_type": {"type": "string", "enum": DOC_TYPES, "description": "Вид документа"},
        "doc_subtype": {"type": "string", "description": "Уточнение вида, например 'Апелляционное определение'"},
        "subcategory": {"type": "string", "enum": CIVIL_SUBCATEGORIES, "description": "Только для гражданских дел"},
        "instance": {"type": "string", "enum": INSTANCES},
        "case_numbers": {"type": "array", "items": _TEXT, "description": "Номера дел"},
        "doc_date": {"type": "string", "description": "Дата документа, YYYY-MM-DD"},
        "court": {"type": "string", "description": "Полное название суда"},
        "place": {"type": "string", "description": "Место рассмотрения"},
        "judges": {"type": "array", "items": _PERSON, "description": "Судьи и их роли"},
        "participants": {"type": "array", "items": _PERSON, "description": "Участники и их роли"},
        "subject": {"type": "string", "description": "Предмет спора / суть дела"},
        "articles": {"type": "array", "items": _TEXT, "description": "Упомянутые статьи законов"},
        "outcome": {"type": "string", "enum": OUTCOMES},
        "outcome_text": {"type": "string", "description": "Итог своими словами"},
        "extra": {"type": "object", "additionalProperties": _TEXT, "description": "Остальные поля разметки"},
        "data_notes": {"type": "string", "description": "Примечание о данных, дословно"},
    },
}


SYSTEM_PROMPT = (
    "Ты — агент приёма судебных документов. Тебе дают JSON с полями разметки одного "
    "судебного документа (названия полей могут быть разными). Это единственный источник данных: "
    "самого документа у тебя нет. Верни ТОЛЬКО один JSON-объект (без пояснений и без markdown) "
    "по схеме, которая приведена ниже.\n"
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
    "- Всё, что не подошло ни в одно поле, положи в extra как пары ключ-значение.\n"
    "- Поле с примечанием о данных передай в data_notes дословно.\n"
    "- Если тебе сообщили об ошибке, верни исправленный JSON-объект целиком.\n\n"
    "Схема ответа (JSON Schema):\n" + json.dumps(RESPONSE_SCHEMA, ensure_ascii=False)
)


class CourtDocumentAgent:
    DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
    DEFAULT_MODEL = "openai/gpt-oss-120b"
    MAX_ATTEMPTS = 4   # сколько раз просим LLM ответить (первый раз + исправления)

    def __init__(self, storage_dir="court_storage"):
        """Запоминает папку хранилища и подключается к LLM."""
        from openai import OpenAI  # Groq работает через OpenAI SDK

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("Задай GROQ_API_KEY (ключ из console.groq.com)")

        self.storage = Path(storage_dir)
        self.model = os.environ.get("LLM_MODEL", self.DEFAULT_MODEL)
        self.client = OpenAI(api_key=api_key,
                             base_url=os.environ.get("LLM_BASE_URL", self.DEFAULT_BASE_URL))

    # ------------------------------------------------------------------
    # Главная функция
    # ------------------------------------------------------------------
    def process(self, markup: dict, document_path) -> dict:
        """
        Главная функция агента.
        markup        — разметка документа (dict)
        document_path — путь к файлу документа
        Возвращает словарь с путями к сохранённым файлам и классификацией.
        """
        document_path = Path(document_path)
        if not document_path.is_file():
            raise FileNotFoundError(f"Файл документа не найден: {document_path}")

        record = self.classify(markup)
        return self.save(record, markup, document_path)

    def process_file(self, markup_json_path, document_path) -> dict:
        """То же, что process, но разметка берётся из JSON-файла."""
        with open(markup_json_path, encoding="utf-8") as f:
            markup = json.load(f)
        return self.process(markup, document_path)

    # ------------------------------------------------------------------
    # Шаг 1. Классификация через LLM
    # ------------------------------------------------------------------
    def classify(self, markup: dict) -> dict:
        """
        Отправляет разметку в LLM и возвращает проверенную классификацию.
        Если ответ LLM неправильный — сообщает ей об ошибке и просит исправить.
        """
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Поля разметки документа:\n"
                                        + json.dumps(markup, ensure_ascii=False, indent=2)},
        ]
        last_error = None

        for _ in range(self.MAX_ATTEMPTS):
            answer = self.ask_llm(messages)
            messages.append({"role": "assistant", "content": answer})
            try:
                return self.check_answer(json.loads(answer))
            except ValueError as error:   # сюда же попадает «битый» JSON
                last_error = error
                messages.append({"role": "user",
                                 "content": f"Ошибка: {error}. Верни исправленный JSON-объект целиком."})

        raise RuntimeError(f"LLM не дала корректный ответ за {self.MAX_ATTEMPTS} попытки. "
                           f"Последняя ошибка: {last_error}")

    def ask_llm(self, messages: list) -> str:
        """Один запрос к LLM. Возвращает текст ответа (должен быть JSON)."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0,
        )
        return response.choices[0].message.content or ""

    # ------------------------------------------------------------------
    # Шаг 2. Проверка ответа LLM
    # ------------------------------------------------------------------
    @staticmethod
    def check_answer(answer: dict) -> dict:
        """
        Проверяет, что LLM вернула допустимые значения.
        При ошибке бросает ValueError с понятным текстом (он уйдёт обратно в LLM).
        """
        if not isinstance(answer, dict):
            raise ValueError("ответ должен быть JSON-объектом")

        # обязательные поля из справочников
        for field, allowed in (("court_branch", COURT_BRANCHES),
                               ("category", CATEGORIES),
                               ("doc_type", DOC_TYPES)):
            if answer.get(field) not in allowed:
                raise ValueError(f"{field}='{answer.get(field)}' недопустимо. Допустимо: {allowed}")

        # необязательные поля из справочников
        for field, allowed in (("instance", INSTANCES),
                               ("outcome", OUTCOMES),
                               ("subcategory", CIVIL_SUBCATEGORIES)):
            value = answer.get(field)
            if value and value not in allowed:
                raise ValueError(f"{field}='{value}' недопустимо. Допустимо: {allowed}")

        case_numbers = [str(c).strip() for c in answer.get("case_numbers") or [] if str(c).strip()]
        if not case_numbers:
            raise ValueError("case_numbers должен быть непустым списком строк")
        if not str(answer.get("court", "")).strip():
            raise ValueError("court обязателен")

        date = answer.get("doc_date")
        if date and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(date)):
            raise ValueError(f"doc_date='{date}' должен быть в формате YYYY-MM-DD")

        # убираем пустые поля
        record = {key: value for key, value in answer.items() if value not in (None, "", [], {})}
        record["case_numbers"] = case_numbers
        return record

    # ------------------------------------------------------------------
    # Шаг 3. Сохранение в хранилище
    # ------------------------------------------------------------------
    def save(self, record: dict, markup: dict, document_path: Path) -> dict:
        """
        Копирует документ в папку <Ветвь суда>/<Категория дел>/<Вид документа>/
        под именем ВИД_ДОКУМЕНТА_номер дела.расширение и кладёт рядом .meta.json.
        Существующие файлы с тем же именем перезаписываются.
        """
        folder = (self.storage
                  / clean_name(record["court_branch"])
                  / clean_name(record["category"])
                  / clean_name(record["doc_type"]))
        folder.mkdir(parents=True, exist_ok=True)

        file_stem = clean_name(f"{record['doc_type']}_{record['case_numbers'][0]}")
        extension = document_path.suffix.lower()

        new_document_path = folder / f"{file_stem}{extension}"
        shutil.copyfile(document_path, new_document_path)

        meta_path = folder / f"{file_stem}.meta.json"
        meta = {
            "classification": record,
            "original_file_name": document_path.name,
            "source_markup": markup,   # исходная разметка целиком
            "model": self.model,
        }
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        return {
            "status": "saved",
            "document_path": str(new_document_path),
            "meta_path": str(meta_path),
            "folder": str(folder.relative_to(self.storage)),
            "court_branch": record["court_branch"],
            "category": record["category"],
            "doc_type": record["doc_type"],
            "case_numbers": record["case_numbers"],
        }


def clean_name(text: str) -> str:
    """
    Делает строку пригодной для имени файла или папки:
    всё, кроме букв, цифр, пробела, точки, дефиса и _, заменяется на _.
    Например '2-1490/2017' -> '2-1490_2017'.
    """
    name = re.sub(r"[^\w .\-]", "_", str(text)).strip(" ._")
    return name[:80] or "без_названия"


def main():
    """Запуск из консоли: python court_document_agent.py --markup m.json --document d.rtf"""
    parser = argparse.ArgumentParser(description="Раскладка судебного документа по папкам хранилища")
    parser.add_argument("--markup", required=True, help="JSON с полями разметки")
    parser.add_argument("--document", required=True, help="файл документа")
    parser.add_argument("--storage", default="court_storage", help="корневая папка хранилища")
    args = parser.parse_args()

    agent = CourtDocumentAgent(storage_dir=args.storage)
    result = agent.process_file(args.markup, args.document)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

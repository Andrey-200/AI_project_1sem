import argparse
import json
import os
import re
import shutil
import urllib.request
from pathlib import Path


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
    DEFAULT_BASE_URL = "http://localhost:11434"   
    DEFAULT_MODEL = "qwen3:8b"
    MAX_ATTEMPTS = 4

    def __init__(self, storage_dir="court_storage"):
        self.storage = Path(storage_dir)
        self.model = os.environ.get("LLM_MODEL", self.DEFAULT_MODEL)
        self.base_url = os.environ.get("LLM_BASE_URL", self.DEFAULT_BASE_URL).rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]

    def process(self, markup: dict, document_path) -> dict:
        document_path = Path(document_path)
        if not document_path.is_file():
            raise FileNotFoundError(f"Файл документа не найден: {document_path}")

        self.tokens = {"input": 0, "output": 0, "total": 0, "requests": 0, "seconds": 0.0}

        record = self.classify(markup)
        return self.save(record, markup, document_path)

    def process_file(self, markup_json_path, document_path) -> dict:
        with open(markup_json_path, encoding="utf-8") as f:
            markup = json.load(f)
        return self.process(markup, document_path)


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
            except ValueError as error:
                last_error = error
                messages.append({"role": "user",
                                 "content": f"Ошибка: {error}. Верни исправленный JSON-объект целиком."})

        raise RuntimeError(f"LLM не дала корректный ответ за {self.MAX_ATTEMPTS} попытки. "
                           f"Последняя ошибка: {last_error}")

    def ask_llm(self, messages: list) -> str:
        request_body = {
            "model": self.model,
            "messages": messages,
            "stream": False,              
            "format": "json",             
            "keep_alive": "30m",          
            "options": {"temperature": 0},
        }
        request = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            answer = json.loads(response.read().decode("utf-8"))

        self.count_tokens(answer)
        return answer["message"]["content"]

    def count_tokens(self, answer: dict):
        input_tokens = answer.get("prompt_eval_count", 0)
        output_tokens = answer.get("eval_count", 0)
        self.tokens["input"] += input_tokens
        self.tokens["output"] += output_tokens
        self.tokens["total"] += input_tokens + output_tokens
        self.tokens["requests"] += 1
        self.tokens["seconds"] = round(self.tokens["seconds"] + answer.get("total_duration", 0) / 1e9, 2)

    @staticmethod
    def check_answer(answer: dict) -> dict:
        if not isinstance(answer, dict):
            raise ValueError("ответ должен быть JSON-объектом")

        
        for field, allowed in (("court_branch", COURT_BRANCHES),
                               ("category", CATEGORIES),
                               ("doc_type", DOC_TYPES)):
            if answer.get(field) not in allowed:
                raise ValueError(f"{field}='{answer.get(field)}' недопустимо. Допустимо: {allowed}")

        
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

        
        record = {key: value for key, value in answer.items() if value not in (None, "", [], {})}
        record["case_numbers"] = case_numbers
        return record


    def save(self, record: dict, markup: dict, document_path: Path) -> dict:
        folder = (self.storage
                  / clean_name(record["court_branch"])
                  / clean_name(record["category"])
                  / clean_name(record["doc_type"]))
        folder.mkdir(parents=True, exist_ok=True)

        extension = document_path.suffix.lower()
        file_stem = free_name(folder, clean_name(f"{record['doc_type']}_{record['case_numbers'][0]}"), extension)

        new_document_path = folder / f"{file_stem}{extension}"
        shutil.copyfile(document_path, new_document_path)

        meta_path = folder / f"{file_stem}.meta.json"
        meta = {
            "classification": record,
            "original_file_name": document_path.name,
            "source_markup": markup,   
            "model": self.model,
            "tokens": self.tokens,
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
            "tokens": self.tokens,   
        }


def clean_name(text: str) -> str:
    name = re.sub(r"[^\w .\-]", "_", str(text)).strip(" ._")
    return name[:80] or "без_названия"


def free_name(folder: Path, file_stem: str, extension: str) -> str:
    def is_taken(stem):
        return (folder / f"{stem}{extension}").exists() or (folder / f"{stem}.meta.json").exists()

    if not is_taken(file_stem):
        return file_stem
    clone_number = 1
    while is_taken(f"{file_stem}_{clone_number}"):
        clone_number += 1
    return f"{file_stem}_{clone_number}"


def main():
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

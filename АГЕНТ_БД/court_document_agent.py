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
    "На входе JSON с разметкой одного судебного документа. Названия полей могут отличаться. "
    "Текста документа нет, работай только с разметкой. Ответь одним JSON-объектом по схеме ниже, "
    "без пояснений и markdown.\n"
    "Правила:\n"
    "- Не добавляй сведений, которых нет в разметке. Если поля нет, не передавай его. "
    "Исключение - instance: его заполняй всегда.\n"
    "- court_branch: 'Верховный суд РФ' - только Верховный Суд Российской Федерации. "
    "Верховные суды республик, краевые, областные, районные и городские суды - 'Суды общей юрисдикции'. "
    "Мировой судья или судебный участок - 'Мировые судьи'. Арбитражный суд - 'Арбитражные суды'.\n"
    "- category по кодексам в статьях: УК РФ, УПК РФ - 'Уголовные дела'; КоАП РФ - "
    "'Административные правонарушения'; КАС РФ - 'Административные дела'; АПК РФ и любые дела "
    "арбитражных судов - 'Экономические споры'; ГПК, ГК, ТК, СК, ЖК РФ - 'Гражданские дела'. "
    "Приговор всегда относится к уголовным делам. Постановление со статьями УК или УПК - тоже уголовное, "
    "даже если поле о правонарушении пустое.\n"
    "- category по номеру дела: 1-, 22-, 10- - уголовные; 2-, 33- - гражданские; 2а-, 33а- - "
    "административные дела; 5-, 12-, 7- - административные правонарушения; А40-... - экономические споры. "
    "Индексы Верховного Суда: УД, П - уголовные; КГ, ПВ - гражданские; КАД, НАД - административные дела; "
    "ЭС, ПЭК - экономические споры.\n"
    "- 'Прочее' ставь, только если ни одного из этих признаков нет.\n"
    "- instance: 'Апелляционное ...' - 'Апелляция'; 'Кассационное ...' - 'Кассация'; постановление "
    "Президиума ВС РФ - 'Надзор'; пересмотр по новым или вновь открывшимся обстоятельствам и решения "
    "по жалобам на постановления по делам об административных правонарушениях - 'Пересмотр'; "
    "в остальных случаях - 'Первая инстанция'.\n"
    "- category, doc_type и остальные перечни бери только из допустимых значений.\n"
    "- Дата в формате YYYY-MM-DD ('30 июня 2017 года' -> 2017-06-30).\n"
    "- Имена и обезличенные обозначения (ФИО1, Т.Е.В.) оставляй как в разметке.\n"
    "- Участников (истец, ответчик, подсудимый, защитник, прокурор и т.д.) клади в participants "
    "с указанием роли.\n"
    "- Поля разметки, которым нет места в схеме, клади в extra как пары ключ-значение.\n"
    "- Примечание о данных переноси в data_notes без изменений.\n"
    "- Если получил сообщение об ошибке, верни исправленный JSON-объект полностью.\n\n"
    "Схема ответа (JSON Schema):\n" + json.dumps(RESPONSE_SCHEMA, ensure_ascii=False)
)


# Проверка ответа модели по однозначным признакам разметки.
# Исправления сохраняются в meta.json, поле classification.rule_corrections.

BRANCH_RULES = [
    (r"верховн\w*\s+суд\w*\s+российской\s+федерации|президиум\w*\s+верховного\s+суда\s+российской",
     "Верховный суд РФ"),
    (r"миров\w*\s+суд|судебн\w*\s+участ", "Мировые судьи"),
    (r"арбитражн\w*\s+суд", "Арбитражные суды"),
    (r"(районн|городск|областн|краев|окружн|межрайонн|гарнизонн)\w*\s+суд|верховн\w*\s+суд\w*\s+республик",
     "Суды общей юрисдикции"),
]

# Порядок важен: сначала индексы ВС и арбитража, потом общие префиксы.
CASE_NUMBER_RULES = [
    (r"^а\d+-", "Экономические споры"),
    (r"-(эс|пэк)\d", "Экономические споры"),
    (r"-(уд|удп|апу|п)\d", "Уголовные дела"),
    (r"-(кг|кгпр|пв)\d", "Гражданские дела"),
    (r"-(кад|ка|над|апа)\d", "Административные дела"),
    (r"-ад\d", "Административные правонарушения"),
    (r"^0?(2а|а|33а|11а|66а|8а|88а)-", "Административные дела"),
    (r"^(1|22|22к|10)-", "Уголовные дела"),
    (r"^0?(5|12|7|21|77)-", "Административные правонарушения"),
    (r"^0?(2|33)-", "Гражданские дела"),
]

CODE_RULES = [
    (r"\bук\s*рф|уголовн\w*\s+кодекс|\bупк\b|уголовно-процессуальн", "Уголовные дела"),
    (r"коап|об административных правонарушениях", "Административные правонарушения"),
    (r"\bкас\s*рф|кодекс\w*\s+административного\s+судопроизводства", "Административные дела"),
    (r"\bапк\s*рф|арбитражн\w*\s+процессуальн", "Экономические споры"),
    (r"\bгпк\s*рф|гражданск\w*\s+процессуальн|\bгк\s*рф|гражданск\w*\s+кодекс|\bтк\s*рф|трудов\w*\s+кодекс"
     r"|\bск\s*рф|семейн\w*\s+кодекс|\bжк\s*рф|жилищн\w*\s+кодекс", "Гражданские дела"),
]

COURT_KEYS = r"^(суд|court|court_name|наименование суда)"
CASE_KEYS = r"номер|№|case|дело"
TITLE_KEYS = r"вид|тип док|doc_kind|kind|заголов"


def markup_text(markup):
    return json.dumps(markup, ensure_ascii=False).lower()


def court_text(markup):
    for key, value in markup.items():
        if isinstance(value, str) and re.search(COURT_KEYS, key.lower()) and re.search(r"суд|участ", value.lower()):
            return value.lower()
    return markup_text(markup)


def case_numbers_of(markup):
    numbers = []
    for key, value in markup.items():
        if re.search(CASE_KEYS, key.lower()):
            values = value if isinstance(value, list) else [value]
            numbers += [str(v).strip().lower() for v in values if v]
    return numbers


def title_of(markup):
    return " ".join(str(v) for k, v in markup.items() if re.search(TITLE_KEYS, k.lower())).lower()


def guess_branch(markup):
    court = court_text(markup)
    for pattern, branch in BRANCH_RULES:
        if re.search(pattern, court):
            return branch
    return None


def guess_category(markup, doc_type=""):
    for number in case_numbers_of(markup):
        for pattern, category in CASE_NUMBER_RULES:
            if re.search(pattern, number):
                return category, f"индекс номера дела {number}"

    text = markup_text(markup)
    if doc_type == "Приговор" or "приговор" in text[:400]:
        return "Уголовные дела", "приговор"

    counts = sorted(((len(re.findall(p, text)), c) for p, c in CODE_RULES), reverse=True)
    if counts[0][0] > counts[1][0]:
        return counts[0][1], "упомянутые кодексы"
    return None, ""


def guess_instance(markup, branch, category):
    text = markup_text(markup)
    title = title_of(markup)
    numbers = case_numbers_of(markup)

    if "новых обстоятельств" in text or "вновь открывшихся" in text:
        return "Пересмотр"
    if "президиум" in title or "президиум" in text[:600]:
        return "Надзор"
    if "апелляц" in title:
        return "Апелляция"
    if "кассац" in title:
        return "Кассация"
    if branch == "Верховный суд РФ":
        return "Кассация"
    if branch == "Арбитражные суды":
        if re.search(r"суд\w* \w+ округа", text):
            return "Кассация"
        if "апелляционн" in court_text(markup):
            return "Апелляция"
        return "Первая инстанция"

    complaint = re.search(r"(рассмотрев|по)\s[^\"]{0,80}(жалоб|протест)", text)
    if any(re.search(r"^0?(12|7|21|77)-", n) for n in numbers) or (
            category == "Административные правонарушения" and complaint):
        return "Пересмотр"
    if any(re.search(r"^(33|22|22к|33а|11а|66а)-", n) for n in numbers) or \
            re.search(r"апелляционн\w+\s+(жалоб|представлен)", text):
        return "Апелляция"
    if branch != "Мировые судьи" and re.search(r"кассационн\w+\s+(жалоб|представлен)", text):
        return "Кассация"
    return "Первая инстанция"


class CourtDocumentAgent:
    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_MODEL = "qwen3:8b"
    MAX_ATTEMPTS = 4
    REQUEST_TIMEOUT = 180

    def __init__(self, storage_dir="court_storage"):
        self.storage = Path(storage_dir)
        self.model = os.environ.get("LLM_MODEL", self.DEFAULT_MODEL)
        self.base_url = os.environ.get("LLM_BASE_URL", self.DEFAULT_BASE_URL).rstrip("/")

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
                record = self.check_answer(json.loads(answer))
            except ValueError as error:
                last_error = error
                messages.append({"role": "user",
                                 "content": f"Ошибка: {error}. Верни исправленный JSON-объект целиком."})
                continue
            return self.apply_rules(record, markup)

        raise RuntimeError(f"LLM не дала корректный ответ за {self.MAX_ATTEMPTS} попытки. "
                           f"Последняя ошибка: {last_error}")

    def ask_llm(self, messages: list) -> str:
        request_body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "think": False,
            "options": {"temperature": 0, "num_predict": 1024},
        }
        request = urllib.request.Request(
            self.base_url + "/api/chat",
            data=json.dumps(request_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.REQUEST_TIMEOUT) as response:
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

    @staticmethod
    def apply_rules(record: dict, markup: dict) -> dict:
        fixes = []

        branch = guess_branch(markup)
        if branch and record.get("court_branch") != branch:
            fixes.append(f"court_branch: {record.get('court_branch')} -> {branch}")
            record["court_branch"] = branch

        category, reason = guess_category(markup, record.get("doc_type", ""))
        if category and record.get("category") != category:
            fixes.append(f"category: {record.get('category')} -> {category} ({reason})")
            record["category"] = category

        instance = guess_instance(markup, record["court_branch"], record["category"])
        current = record.get("instance")
        if current in (None, "", "Не определена") or (
                instance in ("Апелляция", "Кассация", "Надзор", "Пересмотр") and current != instance):
            if current != instance:
                fixes.append(f"instance: {current or '(пусто)'} -> {instance}")
            record["instance"] = instance

        if record["category"] != "Гражданские дела":
            record.pop("subcategory", None)
        if fixes:
            record["rule_corrections"] = fixes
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
    number = 1
    while is_taken(f"{file_stem}_{number}"):
        number += 1
    return f"{file_stem}_{number}"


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

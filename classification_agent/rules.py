import re
 
HEADER_RULES = [
    ("Судебный приказ",     re.compile(r"\bСУДЕБНЫЙ\s+ПРИКАЗ\b")),
    ("Исполнительный лист", re.compile(r"\bИСПОЛНИТЕЛЬНЫЙ\s+ЛИСТ\b")),
    ("Приговор",            re.compile(r"\bПРИГОВОР\b")),
    ("Определение",         re.compile(r"\bОПРЕДЕЛЕНИЕ\b")),
    ("Постановление",       re.compile(r"\bПОСТАНОВЛЕНИЕ\b")),
    ("Решение",             re.compile(r"\b(?:РЕШЕНИЕ|Р\s?Е\s?Ш\s?Е\s?Н\s?И\s?Е)\b")),
]
 
TITLE_RULES = [
    ("Иск",         re.compile(r"(?:^|[.:]\s|\n[ \t]*)(?:Исковое заявление|Иск)\s+(?:о|об|к)\b")),
    ("Ходатайство", re.compile(r"(?:^|[.:]\s|\n[ \t]*)Ходатайство\s+(?:о|об)\b")),
    ("Жалоба",      re.compile(r"(?:^|[.:]\s|\n[ \t]*)(?:(?:Апелляционная|Кассационная|Частная|Надзорная)\s+)?[Жж]алоба(?:\s+(?:на|о|об))?(?:[.\s]|$)")),
    ("Заявление",   re.compile(r"(?:^|[.:]\s|\n[ \t]*)Заявление\s+(?:о|об)\b")),
    # то же заглавными (в реальных бумагах заголовок часто набран так)
    ("Иск",         re.compile(r"\bИСКОВОЕ\s+ЗАЯВЛЕНИЕ\b")),
    ("Ходатайство", re.compile(r"\bХОДАТАЙСТВО\b")),
    ("Жалоба",      re.compile(r"\b(?:(?:АПЕЛЛЯЦИОННАЯ|КАССАЦИОННАЯ|ЧАСТНАЯ|НАДЗОРНАЯ)\s+)?ЖАЛОБА\b")),
    ("Заявление",   re.compile(r"(?<!ИСКОВОЕ )\bЗАЯВЛЕНИЕ\b")),
]
 
VERDICT_RULES = [
    ("Судебный приказ", re.compile(r"\bПРИКАЗАЛ[А]?\b")),
    ("Приговор",        re.compile(r"\bПРИГОВОРИЛ[А]?\b")),
    ("Определение",     re.compile(r"\bОПРЕДЕЛИЛ[А]?\b")),
    ("Постановление",   re.compile(r"\bПОСТАНОВИЛ[А]?\b")),
    ("Решение",         re.compile(r"\bРЕШИЛ[А]?\b")),
]
 
def _unique(text, rules):
    found = {lbl for lbl, rx in rules if rx.search(text)}
    return found.pop() if len(found) == 1 else None
 
def rule_label(text, header_len=150, title_len=400):
    if text.isupper():   # весь текст заглавными: слова-заголовки встречаются и в теле, правилам верить нельзя
        return None
    return (_unique(text[:header_len], HEADER_RULES)
            or _unique(text[:title_len], TITLE_RULES)
            or _unique(text, VERDICT_RULES))
 
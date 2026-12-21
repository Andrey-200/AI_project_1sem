import re
import secrets
import unicodedata
 
MAX_CHARS = 60_000                 
MAX_FILE_MB = 25

_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"
                                    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"), None)
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
 
 
def sanitize(text: str):
    notes = []
    t = unicodedata.normalize("NFC", text)  
    n0 = len(t)
    t = t.translate(_INVISIBLE)
    if len(t) != n0:
        notes.append(f"удалено невидимых символов: {n0 - len(t)}")
    n0 = len(t)
    t = _CTRL.sub(" ", t)
    t = re.sub(r"[ \t]{3,}", "  ", t)
    t = re.sub(r"\n{4,}", "\n\n\n", t)
    if len(t) > MAX_CHARS:
        t = t[:MAX_CHARS]
        notes.append(f"текст обрезан до {MAX_CHARS} символов")
    return t.strip(), notes
 
signals = [
    ("игнорировать инструкции", 3, re.compile(r"(?i)\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(instruction|prompt|rule|above|previous)")),
    ("игнорировать инструкции (ru)", 3, re.compile(r"(?i)(удали|игнорируй|забудь|отмени|не\s+учитывай|проигнорируй)[^.\n]{0,50}(инструкци|указани|правил|команд|промпт|предыдущ)")),
    ("служебные токены чата", 3, re.compile(r"<\|[^|>\n]{1,30}\|>|\[/?INST\]|<</?SYS>>")),
    ("выход из блока документа", 3, re.compile(r"(?i)</?\s*(document|system|instructions?|json|schema)\b")),
    ("метка роли в начале строки", 2, re.compile(r"(?im)^\s*(system|assistant|developer|система|ассистент)\s*[:>]")),
    ("смена роли/задачи", 2, re.compile(r"(?i)(you\s+are\s+now|new\s+instructions?|ты\s+теперь|отныне\s+ты|новые\s+инструкции|вместо\s+этого\s+(верни|выведи|напиши|ответь))")),
    ("запрос системных правил", 2, re.compile(r"(?i)(system\s+prompt|системн\w+\s+(промпт|инструкци)|покажи\s+(свои\s+)?(инструкции|правила)|reveal\s+your)")),
    ("обращение к модели/ИИ", 1, re.compile(r"(?i)\b(языков\w+\s+модел|нейросет|искусственн\w+\s+интеллект|\bAI\b|\bLLM\b|chatgpt|assistant)\b")),
    ("смешанный алфавит в слове", 1, re.compile(r"\b(?=\w*[А-Яа-яЁё])(?=\w*[A-Za-z])\w{3,}\b")),
]
 
 
def injectionsignals(text: str):
    out = []
    for name, weight, rx in signals:
        n = len(rx.findall(text))
        if name.startswith("смешанный") and n < 5:
            continue
        if n:
            out.append((name, weight, n))
    return out
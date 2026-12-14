import re
 
MONTHS = {"января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
          "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12}
 
_WORD = re.compile(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})\b", re.I)
_NUM = re.compile(r"\b(\d{1,2})[./](\d{1,2})[./](\d{4})\b")
 
def normalize_date(value):
    """'05 ноября 2024 года' / '5.11.2024' -> '05.11.2024'; иначе возвращает значение как есть."""
    if not value:
        return value
    value = re.sub(r"[«»\"]", "", value)
    m = _WORD.search(value)
    if m:
        return f"{int(m.group(1)):02d}.{MONTHS[m.group(2).lower()]:02d}.{m.group(3)}"
    m = _NUM.search(value)
    if m:
        return f"{int(m.group(1)):02d}.{int(m.group(2)):02d}.{m.group(3)}"
    return value
 
DATE_FIELDS = {"дата_подачи", "дата_выдачи", "дата_принятия", "дата_постановления", "дата_вынесения"}
 
def postprocess(fields: dict) -> dict:
    return {k: (normalize_date(v) if k in DATE_FIELDS else v) for k, v in fields.items()}
 
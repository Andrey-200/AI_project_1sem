"""extractors.py — извлечение «базовых» полей регулярками.

extract_regex(text, doc_type) -> dict
Возвращает ТОЛЬКО найденные поля. Всё, чего здесь нет (стороны в косвенных падежах,
краткое содержание, состав правонарушения и т. п.), остаётся на LLM.
"""
import re
from postprocess import MONTHS, normalize_date

# ============================================================
# Общие куски
# ============================================================
_MONTHS = "|".join(MONTHS)
_DATE = (r"(?:[«\"]?\d{1,2}[»\"]?\s+(?:" + _MONTHS + r")\s+\d{4}(?:\s*(?:года|г\.|г(?![а-яё])))?"
         r"|\d{1,2}[./]\d{1,2}[./]\d{4})")

_ABBR = {"ст", "ч", "п", "пп", "г", "гг", "ул", "д", "кв", "им", "пр", "пер",
         "обл", "тыс", "мкр", "корп", "стр", "оф"}


def _clean(v):
    if not v:
        return None
    v = re.sub(r"\s+", " ", v).strip(" \t,;:–—-")
    v = re.sub(r"(?<![А-ЯЁA-Z])(?<!руб)\.$", "", v).strip()   # точку убираем, но «И.И.» и «руб.» не трогаем
    return v or None


def _cap(v):
    return v[:1].upper() + v[1:] if v else v


def _sentence_end(text, start, max_len=400):
    """Индекс конца предложения; точки в сокращениях (г., ул., ст.) и инициалах пропускаются."""
    limit = min(len(text), start + max_len)
    for m in re.finditer(r"\n|\.", text[start:limit]):
        i = start + m.start()
        if m.group() == "\n":
            return i
        w = re.search(r"([А-Яа-яЁёA-Za-z]+)$", text[start:i])
        w = w.group(1) if w else ""
        if len(w) == 1 or w.lower() in _ABBR:
            continue
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if nxt in ("", "\n"):
            return i
        if nxt.isspace():
            rest = text[i + 1:].lstrip()
            if not rest or rest[0].isupper() or rest[0].isdigit() or rest[0] in "«\"'":
                return i
    return limit


def _after(rx, text, flags=0, last=False):
    """Текст от конца совпадения rx до конца предложения."""
    ms = list(re.finditer(rx, text, flags))
    if not ms:
        return None
    m = ms[-1] if last else ms[0]
    end = _sentence_end(text, m.end())
    seg = text[m.end():end]
    if text[end:end + 1] == "." and seg.endswith("руб"):
        seg += "."
    return _clean(seg)


# ============================================================
# Суд
# ============================================================
_CITY = (r"г\.\s*(?:[А-ЯЁ][а-яё]+(?:его|ого)[ \t]+[А-ЯЁ][а-яё]+"
         r"|[А-ЯЁ][а-яё]+(?:-на-[А-ЯЁ][а-яё]+|-[А-ЯЁ][а-яё]+)?)")

_COURT_RX = [
    # мировой судья
    re.compile(r"(?i:мирово(?:й|му|го|м)\s+суд(?:ья|ье|ьи|ьей))\s+судебного\s+участка\s+(?:№|N)\s*\d+"
               r"(?:\s+[А-ЯЁ][а-яё]+(?:ого|его)\s+(?:района|округа))?(?:\s+" + _CITY + r")?"),
    # арбитражный апелляционный
    re.compile(r"[А-ЯЁ][а-яё]+(?:ого|ый|ой)\s+арбитражн(?:ого|ый)\s+апелляционн(?:ого|ый)\s+суд(?:а)?"),
    # арбитражный суд
    re.compile(r"Арбитражн(?:ый|ого|ому|ым)\s+суд(?:а|у|ом)?"
               r"(?:\s+(?:города\s+[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)*(?:\s+и\s+[А-ЯЁ][а-яё]+\s+области)?"
               r"|г\.\s*[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
               r"|[А-ЯЁ][а-яё]+(?:ой|ого)\s+(?:области|края)"
               r"|Республики\s+[А-ЯЁ][а-яё]+))?"),
    # районные, городские, областные, краевые, кассационные и т. п.
    re.compile(r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+"
               r"(?:районн(?:ый|ого|ым|ому)|городск(?:ой|ого|им|ому)|областн(?:ой|ого|ым|ому)"
               r"|краев(?:ой|ого|ым|ому)|окружн(?:ой|ого|ым|ому)|гарнизонн(?:ый|ого|ым|ому)"
               r"|кассационн(?:ый|ого|ым|ому))\s+суд(?:а|ом|у|е)?"
               r"(?:\s+общей\s+юрисдикции)?(?:\s+" + _CITY + r")?"),
]

_ORD = {"восьмого": "восьмой", "седьмого": "седьмой", "второго": "второй", "шестого": "шестой",
        "третьего": "третий", "первого": "первый", "восьмым": "восьмой", "седьмым": "седьмой",
        "вторым": "второй", "шестым": "шестой", "третьим": "третий"}
_EXC = {"городского": "городской", "городским": "городской", "городскому": "городской",
        "областного": "областной", "областным": "областной", "областному": "областной",
        "краевого": "краевой", "краевым": "краевой", "краевому": "краевой",
        "окружного": "окружной", "окружным": "окружной", "окружному": "окружной",
        "тверского": "тверской", "тверским": "тверской"}
_SUF = [("ского", "ский"), ("цкого", "цкий"), ("ного", "ный"), ("ого", "ый"),
        ("ским", "ский"), ("цким", "цкий"), ("ным", "ный"), ("ым", "ый"),
        ("скому", "ский"), ("цкому", "цкий"), ("ному", "ный"), ("ому", "ый")]


def _nom_word(w):
    lw = w.lower()
    if lw in _ORD:
        r = _ORD[lw]
    elif lw in _EXC:
        r = _EXC[lw]
    elif lw in ("суда", "судом", "суду", "суде"):
        r = "суд"
    else:
        r = lw
        for suf, rep in _SUF:
            if lw.endswith(suf) and len(lw) > len(suf) + 1:
                r = lw[:-len(suf)] + rep
                break
    return r[:1].upper() + r[1:] if w[:1].isupper() else r


def normalize_court(s):
    """«Ленинским районным судом» / «Ленинского районного суда» -> «Ленинский районный суд»."""
    s = re.sub(r"(?i)^мирово\w*\s+суд\w*", "Мировой судья", s)
    if s.startswith("Мировой судья"):
        return s
    toks = s.split()
    for i, t in enumerate(toks):
        toks[i] = _nom_word(t)
        if t.lower().startswith("суд"):
            break          # дальше идёт город/область, их не склоняем
    return " ".join(toks)


def f_court(text):
    head = text[:600]
    best = None
    for rx in _COURT_RX:
        m = rx.search(head)
        if m and (best is None or m.start() < best.start()
                  or (m.start() == best.start() and m.end() > best.end())):
            best = m
    return normalize_court(re.sub(r"\s+", " ", best.group(0)).strip()) if best else None


# ============================================================
# Даты и номер дела
# ============================================================
def f_date_filing(text):
    """Дата подачи: «Дата: …» или короткая строка с датой в самом конце (подпись)."""
    labs = list(re.finditer(r"(?i:дата(?:\s+(?:подачи|подписания|составления))?)\s*:\s*(" + _DATE + r")", text))
    if labs:
        return normalize_date(labs[-1].group(1))
    lines = [l.strip() for l in text.strip().split("\n")][-6:]
    for line in reversed(lines):
        if len(line) <= 90:
            m = re.search(_DATE, line, re.I)
            if m and len(line[:m.start()]) <= 25:
                return normalize_date(m.group(0))
    return None


def f_date_head(text):
    """Дата акта: «Дата: …» или первая дата в шапке."""
    m = re.search(r"(?i:дата(?:\s+(?:вынесения|принятия|постановления))?)\s*:\s*(" + _DATE + r")", text)
    if m:
        return normalize_date(m.group(1))
    head = text[:350]
    u = head.find("УСТАНОВИЛ")
    if u > 0:
        head = head[:u]
    m = re.search(_DATE, head, re.I)
    return normalize_date(m.group(0)) if m else None


def f_date_issued(text):
    m = re.search(r"(?i:дата\s+выдачи)\s*:?\s*(" + _DATE + r")", text)
    if not m:
        m = re.search(r"(?i:выдан\w*)(?:(?!Взыскать|Обязать|Выселить|Обратить)[^\n]){0,80}?\s(" + _DATE + r")", text)
    return normalize_date(m.group(1)) if m else None


_CASE = r"((?:[АA]\d{2}-\d{1,7}(?:/\d{2,4})?)|(?:\d{1,2}-\d{1,6}/\d{2,4}))"


def f_case_number(text):
    m = re.search(r"(?i:дел\w*)\s*(?:№|N)\s*" + _CASE, text)
    if not m:
        m = re.search(r"(?:№|N)\s*" + _CASE, text[:1500])
    return m.group(1) if m else None


# ============================================================
# Стороны (только по явным меткам «Истец: …»)
# ============================================================
_STOPS = (r"Ответчик\w*|Истец|Истцы|Третье\s+лицо|Цена\s+иска|Взыскатель|Должник|"
          r"Подсудим\w+|Заявитель|Дата|Дело")


def _labelled(label_re):
    rx = re.compile(r"(?<![А-Яа-яЁё])(?i:" + label_re + r")\s*[:–—-]\s*(.+?)"
                    r"(?=\s*(?i:" + _STOPS + r")\s*:|\s+(?i:исковое|заявление|жалоба|ходатайство)\b|\n|$)")

    def fn(text):
        m = rx.search(text)
        if not m:
            return None
        v = re.split(r",\s*(?:проживающ|зарегистрирован|ИНН|ОГРН|адрес|паспорт|\d)", m.group(1))[0]
        return _clean(v)
    return fn


# ============================================================
# Статьи
# ============================================================
_CODES = r"(?:УК|КоАП|ГК|ГПК|АПК|УПК|НК|СК|ТК|ЖК|ЗК|КАС)"
_NUMS = r"\d+(?:\.\d+)?(?:\s*(?:,|и|-|–)\s*\d+(?:\.\d+)?)*"
_REF = (r"(?:(?:п|пп)\.\s*«[а-я]»[,\s]*)?(?:ч\.\s*\d+[,\s]*)?"
        r"(?:ст\.\s*ст\.|ст\.ст\.|ст\.|статьи|статьями|статей)\s*" + _NUMS)
_ART = re.compile(r"((?:" + _REF + r"\s*[,;]\s*)*" + _REF + r")\s*(" + _CODES + r")\s*РФ")


def f_articles(codes=None):
    def fn(text):
        out = []
        for m in _ART.finditer(text):
            if codes and m.group(2) not in codes:
                continue
            refs = re.sub(r"\s+", " ", m.group(1)).strip(" ,;")
            refs = re.sub(r"\b(ч|ст|п|пп)\.(?=[\d«])", r"\1. ", refs)
            s = f"{refs} {m.group(2)} РФ"
            if s not in out:
                out.append(s)
        return "; ".join(out) or None
    return fn


# ============================================================
# Прочие поля
# ============================================================
def _surname_to_nom(w):
    """Родительный падеж фамилии судьи -> именительный (Жилкиной -> Жилкина, Иванова -> Иванов)."""
    if w.endswith("ой"):
        return w[:-2] + "а"
    if re.search(r"(ов|ев|ин|ын)а$", w):
        return w[:-1]
    if w.endswith(("ского", "цкого")):
        return w[:-4] + "ий"
    return w


def f_judge(text):
    ini = r"[А-ЯЁ]\.\s?[А-ЯЁ]\."
    m = re.search(r"((?i:судья|судьи|судье|судьей))\s+((?:[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?)\s+(" + ini + r")"
                  r"|(" + ini + r")\s+([А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?))", text)
    if not m:
        return None
    is_nom = m.group(1).lower() == "судья"
    if m.group(3):                         # «Иванов И.И.»
        sur, ini_s = m.group(2).split()[0], m.group(3)
    else:                                  # «И.И. Иванов»
        sur, ini_s = m.group(5), m.group(4)
    sur = sur if is_nom else _surname_to_nom(sur)
    return _clean(f"{sur} {ini_s}")


def f_resolutive(text):
    ms = list(re.finditer(r"(?i:\bрешил[а]?\b)\s*:?\s*", text))
    if not ms:
        return None
    tail = text[ms[-1].end():]
    cut = re.search(r"\n\s*Дата\s*:|(?i:решение\s+может\s+быть\s+обжаловано|мотивированное\s+решение|"
                    r"председательствующий)", tail)
    return _cap(_clean((tail[:cut.start()] if cut else tail)[:1500]))


def f_punishment(text):
    v = _after(r"(?i:наказание)\s+в\s+виде\s*:?\s*", text, last=True)
    if v:
        return _cap(v)
    m = re.search(r"(?i:назнач\w*)\s+((?:административн\w+\s+)?штраф\s*(?:в\s+размере\s+)?\d[\d\s]*(?:руб\w*\.?|тыс\w*\.?))", text)
    if not m:
        m = re.search(r"(?i:назнач\w*)\s+(административн\w+\s+(?:арест|приостановлени\w+\s+деятельности)"
                      r"\s+на\s+срок\s+\d+\s+(?:суток|сутки))", text)
    return _cap(_clean(m.group(1))) if m else None


def f_place(text):
    return _after(r"(?i:место\s+совершения(?:\s+правонарушения)?)\s*[:–-]\s*", text)


def f_term(text):
    m = re.search(r"(?i:срок\s+предъявления)[^\n:—–]{0,60}?\s*[:—–-]\s*([^\n.]{2,60})", text)
    if m:
        return _clean(m.group(1))
    m = re.search(r"(?i:предъявлен\w*\s+к\s+исполнению\s+(?:в\s+течение\s+)?)([^\n.,;]{2,40})", text)
    if m and re.search(r"\b(лет|года|год|месяц\w*)\b", m.group(1)):
        return _clean(m.group(1))
    m = re.search(r"(?i:срок\w*\s+предъявления)[^\n]{0,60}?\bдо\s+(" + _DATE + r")", text)
    return "до " + normalize_date(m.group(1)) if m else None


_ACTS = {"решения": "Решение", "определения": "Определение", "приговора": "Приговор",
         "постановления": "Постановление", "судебного приказа": "Судебный приказ"}


def f_basis_act(text):
    m = re.search(r"(?i:на\s+основании)\s+(решения|определения|приговора|постановления|судебного\s+приказа)"
                  r"[^\n]{0,80}?\s+от\s+(" + _DATE + r")", text, re.I)
    if not m:
        return None
    act = _ACTS.get(re.sub(r"\s+", " ", m.group(1).lower()), m.group(1))
    return f"{act} от {normalize_date(m.group(2))}"


def f_ruling_content(text):
    m = re.search(r"ОПРЕДЕЛЕНИЕ[.\s]*((?:О|Об|о|об)\s+[а-яё][^\n]{3,200})", text)
    if m:
        return _cap(_clean(text[m.start(1):_sentence_end(text, m.start(1))]))
    m = re.search(r"(?:^|[.\n]\s*)((?:О|Об)\s+[а-яё][^\n]{3,200})", text[:500])
    return _cap(_clean(text[m.start(1):_sentence_end(text, m.start(1))])) if m else None


def subject_after(title_re):
    """Предмет по заголовку: «Ходатайство об отложении…» -> «об отложении…»."""
    rx = re.compile(r"(?i:" + title_re + r")\s+(?=(?:об?)\s+[а-яёА-ЯЁ])")

    def fn(text):
        return _after(rx, text)
    return fn


def f_appeal_object(text):
    v = _after(r"(?i:жалоба)\s+на\s+", text)
    return _cap(v) if v else None


def f_demands(text):
    ms = list(re.finditer(r"(?i:\bпрошу\b)\s*(:?)\s*", text))
    if not ms:
        return None
    m = next((x for x in ms if x.group(1)), ms[-1])        # «ПРОШУ:» (список) в приоритете
    if m.group(1):
        tail = text[m.end():]
        cut = re.search(r"(?i:\n\s*приложени|\n\s*дата\s*:|\n\s*представитель)", tail)
        v = tail[:cut.start()] if cut else tail
        return _cap(_clean(v[:600]))
    return _cap(_clean(text[m.end():_sentence_end(text, m.end())]))



# ============================================================
# Заявитель: «От ООО «…»», «от ответчика Иванова И.И.», «от Верескового Павла Денисовича»
# ============================================================
_ORG = (r"(?:(?:ООО|ОАО|ЗАО|АО|ПАО|НАО)\s*[«\"'][^»\"'\n]{1,60}[»\"']"
        r"|ИП\s+[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?\s+[А-ЯЁ]\.\s?[А-ЯЁ]\.)")
_ROLE = (r"(?:(?:представителя|адвоката)\s+)?"
         r"(?:(?:ответчика|истца|заявителя|третьего\s+лица|обвиняемого|подсудимого|осужденного|"
         r"должника|взыскателя)\s*:?\s*)?")
_SUR = r"[А-ЯЁ][а-яё]+(?:-[А-ЯЁ][а-яё]+)?"
_FROM = r"(?<![А-Яа-яЁё])(?i:от)\s+" + _ROLE
_APPL_ORG = re.compile(_FROM + r"(" + _ORG + r")")
_APPL_INI = re.compile(_FROM + r"(" + _SUR + r")\s+([А-ЯЁ]\.\s?[А-ЯЁ]\.)")
_APPL_FULL = re.compile(_FROM + r"(" + _SUR + r")\s+([А-ЯЁ][а-яё]+)\s+([А-ЯЁ][а-яё]+(?:вича|ьича|ича|вны|чны))")


def f_applicant(text):
    head = text[:700]
    cands = []
    for kind, rx in (("org", _APPL_ORG), ("ini", _APPL_INI), ("full", _APPL_FULL)):
        m = rx.search(head)
        if m:
            cands.append((m.start(), kind, m))
    if not cands:
        return None
    _, kind, m = min(cands, key=lambda c: c[0])
    if kind == "org":
        v = m.group(1)
        mm = re.match(r"ИП\s+(\S+)\s+(.+)", v)          # «ИП Смирнова А.А.» -> «ИП Смирнов А.А.»
        return _clean(f"ИП {_surname_to_nom(mm.group(1))} {mm.group(2)}") if mm else _clean(v)
    if kind == "ini":
        return _clean(f"{_surname_to_nom(m.group(1))} {m.group(2)}")
    # полное ФИО в родительном падеже: ищем то же ФИО в именительном («Я, Вересковый Павел Денисович»)
    stems = [w[:3].lower() for w in m.groups()]
    for n in re.finditer(r"(" + _SUR + r")\s+([А-ЯЁ][а-яё]+)\s+([А-ЯЁ][а-яё]+)", text):
        if [w[:3].lower() for w in n.groups()] == stems and n.group(0) != " ".join(m.groups()):
            return _clean(n.group(0))
    return None


# ============================================================
# Таблица: тип документа -> поле -> функция
# ============================================================
FIELD_EXTRACTORS = {
    "Ходатайство": {"заявитель": f_applicant, "наименование_суда": f_court, "дата_подачи": f_date_filing,
                    "предмет_ходатайства": subject_after(r"ходатайство")},
    "Жалоба": {"заявитель": f_applicant, "наименование_суда": f_court, "дата_подачи": f_date_filing,
               "предмет_обжалования": f_appeal_object, "требования_заявителя": f_demands},
    "Заявление": {"заявитель": f_applicant, "наименование_суда": f_court, "дата_подачи": f_date_filing,
                  "предмет_заявления": subject_after(r"заявление")},
    "Иск": {"истец": _labelled(r"Истец|Истцы"), "ответчик": _labelled(r"Ответчик|Ответчики"),
            "наименование_суда": f_court, "дата_подачи": f_date_filing,
            "предмет_иска": subject_after(r"исковое\s+заявление|иск")},
    "Судебный приказ": {"номер_дела": f_case_number, "дата_выдачи": f_date_issued,
                        "наименование_суда": f_court,
                        "взыскатель": _labelled(r"Взыскатель"), "должник": _labelled(r"Должник")},
    "Исполнительный лист": {"номер_дела": f_case_number, "дата_выдачи": f_date_issued,
                            "наименование_суда": f_court, "наименование_судебного_акта": f_basis_act,
                            "срок_предъявления": f_term,
                            "взыскатель": _labelled(r"Взыскатель"), "должник": _labelled(r"Должник")},
    "Решение": {"наименование_суда": f_court, "дата_принятия": f_date_head,
                "истец": _labelled(r"Истец|Истцы"), "ответчик": _labelled(r"Ответчик|Ответчики"),
                "статьи_законодательства": f_articles(), "резолютивная_часть": f_resolutive},
    "Приговор": {"наименование_суда": f_court, "дата_постановления": f_date_head,
                 "подсудимый": _labelled(r"Подсудим(?:ый|ая)"), "статьи_ук_рф": f_articles({"УК"}),
                 "вид_и_размер_наказания": f_punishment},
    "Определение": {"наименование_суда": f_court, "дата_вынесения": f_date_head,
                    "номер_дела": f_case_number, "заявитель": _labelled(r"Заявитель"),
                    "содержание_определения": f_ruling_content},
    "Постановление": {"наименование_суда": f_court, "дата_вынесения": f_date_head, "судья": f_judge,
                      "место_совершения": f_place, "статьи_законодательства": f_articles(),
                      "вид_и_размер_наказания": f_punishment},
}


def extract_regex(text, doc_type):
    out = {}
    for field, fn in FIELD_EXTRACTORS.get(doc_type, {}).items():
        try:
            v = fn(text)
        except Exception:
            v = None
        if v:
            out[field] = v
    return out
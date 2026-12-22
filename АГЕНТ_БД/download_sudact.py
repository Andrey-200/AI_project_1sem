"""
Скачивает судебные документы с sudact.ru и сразу подписывает правильные ответы
(ветвь суда, категория, вид документа) — получается тестовый набор для evaluate.py.

Набор сбалансированный: документы считаются отдельно для каждого сочетания
«ветвь суда + категория + вид документа», и в каждое сочетание берётся не больше --count штук
(например 20 решений по гражданским делам судов общей юрисдикции, 20 приговоров и т.д.).

Что делает, по шагам:
    1. Открывает страницы списка документов раздела (например https://sudact.ru/regular/?page=1)
       и собирает ссылки на документы вида /regular/doc/<id>/.
    2. Открывает каждый документ и берёт с него:
         ветвь суда   — по разделу сайта (regular = Суды общей юрисдикции и т.д.);
         вид документа — по заголовку («Решение № ...», «Приговор № ...»);
         категорию    — по метке под названием суда («Гражданское», «Уголовное» ...).
    3. Если это сочетание уже набрало --count документов — документ пропускается.
       Иначе текст сохраняется в <папка>/<id>.txt, а метки — строкой в labels.csv.
    4. Раздел заканчивается, когда просмотрено --max-pages страниц списка.
       Редкие сочетания могут так и не набрать --count — в конце будет таблица, сколько чего собрано.

Запуск:
    python download_sudact.py --count 20
    python download_sudact.py --sections regular arbitral --count 20 --max-pages 200 --out dataset

После скачивания:
    - прогоните каждый <id>.txt через вашу разметку и сохраните результат как <id>.json
      рядом с ним (именно это имя уже записано в столбце markup файла labels.csv);
    - запустите проверку:  python evaluate.py --dataset dataset/labels.csv

Скрипт работает аккуратно: пауза между запросами (по умолчанию 0.5 секунды) и остановка,
если сайт ответил ошибкой доступа или показал капчу. Не уменьшайте паузу сильно — сайт может заблокировать.
Если какую-то метку определить не удалось, ячейка останется пустой — её надо заполнить вручную.
Сторонние библиотеки не нужны.
"""

import argparse
import csv
import re
import time
from collections import Counter
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

SITE = "https://sudact.ru"

# раздел сайта -> ветвь суда (как в агенте)
SECTIONS = {
    "regular": "Суды общей юрисдикции",
    "magistrate": "Мировые судьи",
    "arbitral": "Арбитражные суды",
    "vsrf": "Верховный суд РФ",
}

# метка категории на сайте -> категория в агенте
CATEGORY_LABELS = {
    "Гражданское": "Гражданские дела",
    "Административное": "Административные дела",
    "Административные правонарушения": "Административные правонарушения",
    "Уголовное": "Уголовные дела",
}

# слово в заголовке документа -> вид документа в агенте (проверяются по порядку)
DOC_TYPE_WORDS = [
    ("приговор", "Приговор"),
    ("постановлени", "Постановление"),
    ("определени", "Определение"),
    ("решени", "Решение"),
]

LABEL_COLUMNS = ["markup", "court_branch", "category", "doc_type", "url", "title"]


class StopDownload(Exception):
    """Сайт ограничил доступ — дальше качать нельзя."""


class PageText(HTMLParser):
    """Достаёт из HTML-страницы заголовок h1, видимый текст по строкам и все ссылки."""

    SKIP_TAGS = {"script", "style", "noscript"}
    BLOCK_TAGS = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "td", "table", "span", "a"}

    def __init__(self):
        super().__init__()
        self.lines, self.links, self.title = [], [], ""   # links: список [адрес, текст ссылки]
        self._current, self._skip, self._in_h1 = [], 0, False
        self._link_text = None

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self._skip += 1
        if tag == "a":
            self.links.append([dict(attrs).get("href") or "", ""])
            self._link_text = []
        if tag == "h1":
            self._in_h1 = True
        if tag in self.BLOCK_TAGS:
            self._new_line()

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS and self._skip:
            self._skip -= 1
        if tag == "h1":
            self._in_h1 = False
        if tag == "a" and self._link_text is not None:
            self.links[-1][1] = " ".join("".join(self._link_text).split())
            self._link_text = None
        if tag in self.BLOCK_TAGS:
            self._new_line()

    def handle_data(self, data):
        if self._skip:
            return
        self._current.append(data)
        if self._link_text is not None:
            self._link_text.append(data)
        if self._in_h1:
            self.title += data

    def _new_line(self):
        line = " ".join("".join(self._current).split())
        if line:
            self.lines.append(line)
        self._current = []

    def result(self):
        self._new_line()
        return self


def download_page(url: str) -> str:
    """Скачивает страницу и возвращает её HTML. При блокировке бросает StopDownload."""
    request = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (court-document-dataset; student project)",
        "Accept-Language": "ru",
    })
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            html = response.read().decode(response.headers.get_content_charset() or "utf-8", "replace")
    except urllib.error.HTTPError as error:
        if error.code in (403, 429):
            raise StopDownload(f"сайт ответил {error.code} (доступ ограничен)")
        raise
    if "captcha" in html.lower() and "<h1" not in html.lower():
        raise StopDownload("сайт показал капчу")
    return html


def parse(html: str) -> PageText:
    """Разбирает HTML в текст, заголовок и ссылки."""
    parser = PageText()
    parser.feed(html)
    return parser.result()


def find_document_links(section: str, page_number: int) -> list:
    """
    Возвращает документы с одной страницы списка раздела: список (адрес, вид, категория).
    Вид берётся из текста ссылки, категория — из метки рядом с ней в списке.
    Если что-то не удалось понять заранее, там будет None — тогда документ откроем и посмотрим.
    """
    page = parse(download_page(f"{SITE}/{section}/?page={page_number}"))
    pattern = re.compile(rf"^/{section}/doc/[A-Za-z0-9]+/?$")
    links = {}
    for href, text in page.links:
        href = href.replace(SITE, "")
        if pattern.match(href):
            href = href if href.endswith("/") else href + "/"
            if not links.get(href):
                links[href] = text

    titles = set(links.values())
    result = []
    for href, title in links.items():
        doc_type = detect_doc_type(title) if title else None
        category = category_from_list(section, page.lines, title, titles)
        result.append((href, doc_type, category))
    return result


def category_from_list(section: str, lines: list, title: str, titles: set):
    """
    Ищет метку категории в строках списка сразу после заголовка документа
    (до заголовка следующего документа). Не нашли — None.
    """
    if section == "arbitral":
        return "Экономические споры"
    if not title or title not in lines:
        return None
    start = lines.index(title) + 1
    for line in lines[start:start + 8]:
        if line in titles:
            break
        if line in CATEGORY_LABELS:
            return CATEGORY_LABELS[line]
    return None


def detect_doc_type(title: str) -> str:
    """Вид документа по заголовку: 'Решение № 2-1490/2017 от ...' -> 'Решение'."""
    first_words = title.lower().split("№")[0]
    for word, doc_type in DOC_TYPE_WORDS:
        if word in first_words:
            return doc_type
    return "Иной документ"


def detect_category(section: str, lines: list, doc_type: str) -> str:
    """
    Категория дела. Для арбитража — всегда 'Экономические споры'.
    Для остальных — строка страницы, которая целиком равна метке категории
    («Гражданское», «Уголовное» ...). Если метки нет, но это приговор — 'Уголовные дела'.
    Если ничего не нашлось — пустая строка (заполнить вручную).
    """
    if section == "arbitral":
        return "Экономические споры"
    for line in lines:
        if line in CATEGORY_LABELS:
            return CATEGORY_LABELS[line]
    if doc_type == "Приговор":
        return "Уголовные дела"
    return ""


def document_text(page: PageText) -> str:
    """
    Текст самого документа: всё, что идёт после заголовка h1.
    (Меню сайта и шапка остаются выше заголовка и в файл не попадают.)
    """
    title = " ".join(page.title.split())
    start = page.lines.index(title) + 1 if title in page.lines else 0
    return "\n".join(page.lines[start:])


def download_document(link: str, section: str) -> tuple:
    """Скачивает один документ. Возвращает (строка для labels.csv, текст документа)."""
    doc_id = link.rstrip("/").split("/")[-1]
    page = parse(download_page(SITE + link))
    title = " ".join(page.title.split())
    doc_type = detect_doc_type(title)
    text = title + "\n\n" + document_text(page)

    row = {
        "markup": f"{doc_id}.json",
        "court_branch": SECTIONS[section],
        "category": detect_category(section, page.lines, doc_type),
        "doc_type": doc_type,
        "url": SITE + link,
        "title": title,
    }
    return row, text


def group_key(row: dict) -> tuple:
    """Сочетание, по которому считаем документы: (ветвь суда, категория, вид документа)."""
    return row["court_branch"], row["category"], row["doc_type"]


def possible_categories(section: str) -> list:
    """Какие категории бывают в разделе ('' — категорию не удалось определить)."""
    if section == "arbitral":
        return ["Экономические споры"]
    return list(CATEGORY_LABELS.values()) + [""]


def already_full(counts, section: str, doc_type, category, limit: int) -> bool:
    """
    True, если по данным из списка понятно, что такое сочетание уже набрано — документ можно не открывать.
    Если неизвестна категория, проверяем все категории раздела; если неизвестен вид — не пропускаем.
    """
    if doc_type is None:
        return False
    branch = SECTIONS[section]
    categories = [category] if category else possible_categories(section)
    return all(counts[(branch, c, doc_type)] >= limit for c in categories)


def print_summary(counts, limit: int):
    """Таблица: сколько документов собрано в каждом сочетании."""
    print("\nСобрано по сочетаниям (ветвь | категория | вид: количество):")
    for (branch, category, doc_type), number in sorted(counts.items()):
        mark = "" if number >= limit else "   <- меньше нормы"
        print(f"  {branch} | {category or 'категория не найдена'} | {doc_type}: {number}{mark}")


def read_existing_labels(labels_path: Path) -> list:
    """Читает уже скачанное, чтобы при повторном запуске не качать документы заново."""
    if not labels_path.exists():
        return []
    with open(labels_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def save_labels(labels_path: Path, rows: list):
    """Сохраняет labels.csv в формате, который понимает evaluate.py."""
    with open(labels_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_COLUMNS, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Скачивание документов sudact.ru для тестового набора")
    parser.add_argument("--sections", nargs="+", default=list(SECTIONS), choices=list(SECTIONS),
                        help="разделы сайта (по умолчанию все четыре)")
    parser.add_argument("--count", type=int, default=20,
                        help="сколько документов в каждом сочетании ветвь + категория + вид")
    parser.add_argument("--out", default="dataset", help="папка для документов и labels.csv")
    parser.add_argument("--pause", type=float, default=0.5, help="пауза между запросами, секунд")
    parser.add_argument("--max-pages", type=int, default=100,
                        help="сколько страниц списка просматривать в каждом разделе")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / "labels.csv"
    rows = read_existing_labels(labels_path)

    counts = Counter(group_key(row) for row in rows)   # сколько уже собрано в каждом сочетании
    checked = {row["url"] for row in rows}             # какие документы уже смотрели

    try:
        for section in args.sections:
            print(f"\nРаздел {section} ({SECTIONS[section]})", flush=True)

            for page_number in range(1, args.max_pages + 1):
                links = find_document_links(section, page_number)
                time.sleep(args.pause)
                if not links:
                    print(f"  на странице {page_number} ссылок не найдено, раздел закончен")
                    break

                for link, list_doc_type, list_category in links:
                    if SITE + link in checked:
                        continue
                    # вид и категория видны уже в списке — если сочетание набрано, не тратим запрос
                    if already_full(counts, section, list_doc_type, list_category, args.count):
                        continue
                    checked.add(SITE + link)

                    try:
                        row, text = download_document(link, section)
                    except StopDownload:
                        raise
                    except Exception as error:
                        print(f"  пропущен {link}: {error}")
                        time.sleep(args.pause)
                        continue
                    time.sleep(args.pause)

                    key = group_key(row)
                    if counts[key] >= args.count:
                        continue   # это сочетание уже набрано

                    doc_id = link.rstrip("/").split("/")[-1]
                    (out_dir / f"{doc_id}.txt").write_text(text, encoding="utf-8")
                    rows.append(row)
                    counts[key] += 1
                    save_labels(labels_path, rows)   # сохраняем после каждого документа
                    print(f"  {row['doc_type']} | {row['category'] or 'категория не найдена'}: "
                          f"{counts[key]}/{args.count}", flush=True)
    except StopDownload as reason:
        print(f"\nОстановлено: {reason}. Скачанное сохранено, можно продолжить позже тем же запуском.")
    except KeyboardInterrupt:
        print("\nОстановлено вручную. Скачанное сохранено.")

    print_summary(counts, args.count)
    no_category = sum(1 for row in rows if not row["category"])
    print(f"\nВсего документов: {len(rows)}. Без категории (заполнить вручную): {no_category}")
    print(f"Метки: {labels_path}")


if __name__ == "__main__":
    main()

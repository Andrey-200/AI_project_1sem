
from converters import save_result_rtf
import json
from pathlib import Path
from llm_client import call_llm
from doc_analyzer import analyze as analyze_document

from spans_extractor import extract, _build_spans_from_text

MAX_STEPS = 5



def tool_analyze_document(path: str) -> dict:
    r = extract(path)
    if r.get("status") in ("unsupported", "corrupted", "error"):
        return {"ok": False, **r}
    res = analyze_document(r["text"])
    return {"ok": True, **res}

def tool_extract_file(path: str) -> dict:
    r = extract(path)
    if r.get("status") in ("unsupported", "corrupted", "error"):
        return {"ok": False, **r}
    return {"ok": True, "text": r["text"], "n_words": len(r["spans"])}


def tool_check_spans(path: str) -> dict:
    r = extract(path)
    if r.get("status") in ("unsupported", "corrupted", "error"):
        return {"ok": False, **r}
    rebuilt = _build_spans_from_text(r["text"])
    match = rebuilt == r["spans"]
    return {"ok": True, "spans_valid": match, "n_words": len(rebuilt)}


def tool_finish(summary: str) -> dict:
    return {"ok": True, "finished": True, "summary": summary}


TOOLS = {
    "extract_file": (tool_extract_file,
                     "извлечь text и spans из файла; аргумент: path"),
    "check_spans":  (tool_check_spans,
                     "проверить согласованность спанов с текстом; аргумент: path"),
    "finish":       (tool_finish,
                     "завершить работу; args: {\"summary\": \"файл X: слов N, спаны корректны/нет, тип документа Y, поля: Z\"}"),
    "analyze_document": (tool_analyze_document,
                         "определить тип судебного документа и извлечь поля (суд, даты, стороны); аргумент: path"),

}

TOOLS_DESCRIPTION = "\n".join(f'- "{name}": {desc}' for name, (fn, desc) in TOOLS.items())


SYSTEM_PROMPT = f"""Ты — агент по обработке судебных документов. У тебя есть инструменты:

{TOOLS_DESCRIPTION}



Работай строго по шагам:
1) extract_file — извлечь текст (один раз, повторно не вызывай);
2) check_spans — проверить спаны;
3) analyze_document — определить тип документа и извлечь поля;
4) finish — итог: имя файла, число слов, корректны ли спаны, тип документа, сколько полей найдено.
Не пропускай шаги.

Отвечай СТРОГО одним JSON-объектом без пояснений:
{{"thought": "краткое рассуждение", "tool": "имя_инструмента", "args": {{"path": "..."}}, "tool_args": {{}} }}
Для finish используй "args": {{"summary": "..."}}"""



ORDER = ["extract_file", "check_spans", "analyze_document"]  # обязательный порядок

def run_agent(path: str) -> dict:
    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    history.append({"role": "user",
                    "content": f"Обработай файл: {Path(path).name}"})

    facts = {}   # копим результаты инструментов
    done = set() # какие шаги уже выполнены

    for step in range(1, MAX_STEPS + 1):
        decision = call_llm(history)
        tool_name = decision.get("tool")
        if tool_name not in TOOLS:
            history.append({"role": "assistant",
                            "content": f"Неизвестный инструмент {tool_name}, доступно: {list(TOOLS)}"})
            continue

        args = decision.get("args") or {}
        path_arg = args.get("path", path)

        if tool_name in ORDER:
            for name in ORDER[:ORDER.index(tool_name)]:
                if name not in done:
                    pr = TOOLS[name][0](path_arg)
                    done.add(name)
                    print(f"[шаг {step}*] (догнали пропущенный) -> {name}: {pr}")
                    if name == "extract_file":
                        facts["n_words"] = pr.get("n_words")
                    elif name == "check_spans":
                        facts["spans_valid"] = pr.get("spans_valid")
                    elif name == "analyze_document":
                        facts["doc_type"] = pr.get("document_type")
                        facts["n_fields"] = sum(v is not None for v in pr.get("fields", {}).values())
                    history.append({"role": "user",
                                    "content": f"Результат {name}: {json.dumps(pr, ensure_ascii=False)}"})

        result = TOOLS[tool_name][0](path_arg)
        done.add(tool_name)
        print(f"[шаг {step}] {decision.get('thought', '')} -> {tool_name}: {result}")

        if tool_name == "extract_file":
            facts["n_words"] = result.get("n_words")
        elif tool_name == "check_spans":
            facts["spans_valid"] = result.get("spans_valid")
        elif tool_name == "analyze_document":
            facts["doc_type"] = result.get("document_type")
            facts["n_fields"] = sum(v is not None for v in result.get("fields", {}).values())

        if tool_name == "finish":
            summary = result["summary"]
            if len(summary) < 40:
                parts = [f"файл {Path(path).name}"]
                if "n_words" in facts:
                    parts.append(f"слов {facts['n_words']}")
                if "spans_valid" in facts:
                    parts.append("спаны корректны" if facts["spans_valid"] else "спаны некорректны")
                if "doc_type" in facts:
                    parts.append(f"тип: {facts['doc_type']}, извлечено полей: {facts.get('n_fields', 0)}")
                summary = "; ".join(parts)
            return {"ok": True, "steps": step, "summary": summary}

        history.append({"role": "assistant", "content": json.dumps(decision, ensure_ascii=False)})
        history.append({"role": "user", "content": f"Результат: {json.dumps(result, ensure_ascii=False)}"})

    return {"ok": False, "error": f"агент не завершил работу за {MAX_STEPS} шагов"}


    return {"ok": False, "error": f"агент не завершил работу за {MAX_STEPS} шагов"}

result = run_agent("test1.txt")
print(json.dumps(save_result_rtf(result, "test1_report.rtf"), ensure_ascii=False))


if __name__ == "__main__":
    import sys
    print(json.dumps(run_agent(sys.argv[1]), ensure_ascii=False, indent=2))

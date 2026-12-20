# llm_client.py
"""Подключение к LLM через OpenAI-совместимый API (Ollama, vLLM, YandexGPT...).

Конфигурация через переменные окружения:
  LLM_API_KEY    — ключ (для Ollama годится любое непустое значение, например "ollama")
  LLM_BASE_URL   — адрес, например http://localhost:11434/v1
  LLM_MODEL      — имя модели, например qwen2.5:3b
"""

import os
import re
import json

from openai import OpenAI

_llm_client = None


def _get_client() -> OpenAI:
    global _llm_client
    if _llm_client is None:
        _llm_client = OpenAI(
            api_key=os.environ["LLM_API_KEY"],
            base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"),
        )
    return _llm_client


def _extract_json(raw: str) -> dict:
    """LLM любит оборачивать JSON в ```json ...``` или добавлять текст вокруг.
    Достаём первый сбалансированный JSON-объект."""
    raw = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)
    if m:
        raw = m.group(1).strip()
    start = raw.find("{")
    if start == -1:
        raise ValueError(f"в ответе нет JSON: {raw[:200]}")
    depth = 0
    for i in range(start, len(raw)):
        if raw[i] == "{":
            depth += 1
        elif raw[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(raw[start:i + 1])
    raise ValueError("JSON не закрыт")


def call_llm(messages: list, max_retries: int = 2) -> dict:
    """Один запрос к LLM. messages — список сообщений в формате OpenAI.
    Возвращает решение агента: {'tool', 'args', ...}."""
    client = _get_client()
    model = os.environ["LLM_MODEL"]

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=300,
            )
            content = resp.choices[0].message.content
            return _extract_json(content)
        except Exception as e:
            last_error = e
    raise RuntimeError(f"LLM не ответила за {max_retries + 1} попытки: {last_error}")

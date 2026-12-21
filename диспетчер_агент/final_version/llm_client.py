
import os
import re
import json

from openai import OpenAI


_llm_client = None


def _get_client() -> OpenAI:
    global _llm_client

    if _llm_client is None:
        _llm_client = OpenAI(
            api_key=os.environ.get("LLM_API_KEY", "ollama"),
            base_url=os.environ.get(
                "LLM_BASE_URL",
                "http://localhost:11434/v1"
            )
        )

    return _llm_client


def _extract_json(raw: str) -> dict:
    if not raw or not raw.strip():
        raise ValueError("Модель вернула пустой ответ")

    raw = raw.strip()

    match = re.search(r"```(?:json)?\s*(.*?)```", raw, re.S)

    if match:
        raw = match.group(1).strip()

    start = raw.find("{")

    if start == -1:
        raise ValueError(f"В ответе нет JSON: {raw[:500]}")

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
    client = _get_client()
    model = os.environ.get("LLM_MODEL", "qwen3:8b")
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=4096,
                extra_body={"think": False}
            )

            message = resp.choices[0].message
            content = message.content or ""

            if not content.strip():
                content = getattr(message, "reasoning", "") or ""

            return _extract_json(content)

        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"LLM не ответила за {max_retries + 1} попытки: {last_error}"
    )

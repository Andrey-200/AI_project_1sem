"""
LocalHFLLM — локальный инференс LLM через transformers.

Использование:
    from local_llm import LocalHFLLM
    llm = LocalHFLLM("Qwen/Qwen2.5-7B-Instruct")   # или локальный путь
    text = llm.chat_json(system_prompt, user_prompt)
"""

import json
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class LocalHFLLM:
    def __init__(self, model_id="Qwen/Qwen2.5-7B-Instruct",
                 max_new_tokens=1024, device=None):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        dtype = torch.float16 if device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        if device == "cpu":
            self.model.to("cpu")
        self.model.eval()

    def chat(self, system: str, user: str, temperature: float = 0.0) -> str:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen = out[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(gen, skip_special_tokens=True)

    def chat_json(self, system: str, user: str, temperature: float = 0.0) -> str:
        """Возвращает сырой текст; JSON из него извлекает вызывающий код."""
        return self.chat(system, user, temperature=temperature)


def extract_json(text: str) -> str:
    """
    Вырезает JSON-объект из ответа модели:
    снимает ```json ... ``` и берёт от первой { до последней }.
    """
    text = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m:
        return m.group(1)
    i, j = text.find("{"), text.rfind("}")
    if i != -1 and j != -1 and j > i:
        return text[i:j + 1]
    return text


def try_parse_json(text: str):
    """Пытается распарсить JSON; возвращает dict или None."""
    try:
        return json.loads(extract_json(text))
    except Exception:
        return None
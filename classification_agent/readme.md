# Агент классификации и извлечения данных из судебных документов (`classification_agent`)

Агент предназначен для анализа российских судебных документов:
1. Определяет тип документа по одной из 10 категорий: «Ходатайство», «Жалоба», «Заявление», «Иск», «Судебный приказ», «Исполнительный лист», «Решение», «Приговор», «Определение», «Постановление».
2. Извлекает структурированные поля по схеме, закреплённой за каждым типом документа.
3. Комбинирует правила (`rules.py`), регулярные выражения (`extractors.py`), дообученную модель **SetFit** (`trained_model/`) и LLM **Qwen** через OpenAI-совместимый API.
4. Нормализует и очищает результат (`postprocess.py`), возвращая итоговый JSON.

## Структура папки

```text
classification_agent/
├── agent2.py                 # Основной класс LegalDocumentAgent и точка входа
├── extractors.py             # Извлечение полей регулярными выражениями
├── postprocess.py            # Нормализация и чистка извлечённых полей
├── rules.py                  # Правила для эвристической классификации
└── trained_model/            # Дообученная SetFit-модель (хранится через Git LFS)
    ├── model.safetensors     # ~112 MB
    ├── model_head.pkl
    ├── config.json
    ├── config_setfit.json
    ├── tokenizer.json
    ├── 1_Pooling/
    └── 2_Normalize/



Пример запуска: 


if __name__ == "__main__":
    agent = LegalDocumentAgent(
        base_url="http://localhost:11434/v1",  # Порт Ollama
        model="qwen2.5:3b",                 # Имя модели в Ollama
        api_key="ollama"                       # Ключ не нужен, но требуется для SDK
    )

    document_text = """
    текст документа
"""
    result = agent.analyze(document_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))



# Инструкция по установке зависимостей и запуску LLM (Ollama) для `classification_agent`

Данный раздел описывает установку системных утилит, Python-библиотек и локального LLM-сервера **Ollama**, необходимого для работы агента `LegalDocumentAgent`.

---

## 1. Системные требования

- **ОС:** Linux (Ubuntu/Debian рекомендуется), macOS или Windows (через WSL).
- **Python:** версия 3.10 или выше.
- **Git** и **Git LFS** — для загрузки дообученной модели SetFit из репозитория.
- **Ollama** — для локального запуска модели Qwen через OpenAI-совместимый API.
- **Свободное место на диске:** не менее 3–5 ГБ (модель SetFit ~114 МБ + модель Ollama ~2 ГБ).

---

## 2. Установка Git LFS и загрузка модели SetFit

Модель `trained_model/model.safetensors` весит около 112 МБ и хранится в репозитории через Git LFS. Без установленного LFS вместо весов скачается текстовый указатель размером ~130 байт.

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y git git-lfs
git lfs install
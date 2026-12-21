
import sys
from pathlib import Path

CLASSIFICATION_PATH = Path(__file__).resolve().parent.parent / "classification_agent"
sys.path.insert(0, str(CLASSIFICATION_PATH))

from agent2 import LegalDocumentAgent


def process_with_classifier(text: str) -> dict:
    agent = LegalDocumentAgent(base_url="http://localhost:11434/v1", model="qwen3:8b", api_key="ollama")
    result = agent.analyze(text)

    return {"document_type": result.get("document_type"), "fields": result.get("fields", {})}

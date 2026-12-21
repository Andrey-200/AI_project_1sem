
import sys
from pathlib import Path

PROJECT_PATH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_PATH))

from ocr_agent import OCRAgent


def process_with_ocr(file_path: str) -> dict:
    agent = OCRAgent()
    result = agent.process(file_path)

    return {
        "text": result.text,
        "quality": result.quality,
        "backend": result.backend,
        "requires_confirmation": result.requires_confirmation,
        "accepted": result.accepted
    }

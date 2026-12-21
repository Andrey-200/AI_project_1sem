
import sys
from pathlib import Path


PROJECT_PATH = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_PATH / "агент_БД" / "Агент_БД"

sys.path.insert(0, str(DATABASE_PATH))

from court_document_agent import CourtDocumentAgent


def save_with_database(markup: dict, file_path: str, storage_dir: str) -> dict:
    agent = CourtDocumentAgent(storage_dir=storage_dir)
    return agent.process(markup, file_path)

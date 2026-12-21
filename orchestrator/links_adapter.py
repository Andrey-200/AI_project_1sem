
import sys
from pathlib import Path


PROJECT_PATH = Path(__file__).resolve().parent.parent
LINKS_PATH = PROJECT_PATH / "Агент_Связей"

sys.path.insert(0, str(LINKS_PATH))

from court_link_agent_v7 import CourtLinkAgent


def process_links(meta_path: str, storage_dir: str) -> dict:
    agent = CourtLinkAgent(storage_dir=storage_dir, delete_duplicates=True)
    return agent.process(meta_path)

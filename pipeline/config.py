"""Settings: config.yaml for non-secret settings, .env for secrets and MOCK_AI."""
import os
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")


@lru_cache
def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(key: str) -> Path:
    return ROOT / load_config()["paths"][key]


def is_mock() -> bool:
    return os.getenv("MOCK_AI", "true").strip().lower() in {"1", "true", "yes"}

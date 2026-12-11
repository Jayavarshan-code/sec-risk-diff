"""Paths and settings. Nothing here is hardcoded to a company or a person."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
MANIFEST_PATH = DATA_DIR / "manifest.db"
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def gemini_api_key(env_file: Path | None = DEFAULT_ENV_FILE) -> str | None:
    """The Gemini key from the environment or `.env`; None when not set."""
    if env_file is not None:
        load_dotenv(env_file)
    return os.environ.get("GEMINI_API_KEY", "").strip() or None


def ollama_base_url(env_file: Path | None = DEFAULT_ENV_FILE) -> str:
    """Where Ollama runs: `OLLAMA_BASE_URL` (e.g. a Colab tunnel) or this machine."""
    if env_file is not None:
        load_dotenv(env_file)
    return os.environ.get("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"


def ollama_embed_cpu(env_file: Path | None = DEFAULT_ENV_FILE) -> bool:
    """`OLLAMA_EMBED_CPU=1` makes embedding run on the CPU, leaving the GPU idle."""
    if env_file is not None:
        load_dotenv(env_file)
    return os.environ.get("OLLAMA_EMBED_CPU", "").strip().lower() in ("1", "true", "yes")


class MissingUserAgentError(RuntimeError):
    pass


def sec_user_agent(env_file: Path | None = DEFAULT_ENV_FILE) -> str:
    """The identifying User-Agent the SEC requires on every request.

    Read from the `SEC_USER_AGENT` environment variable (or a local `.env`),
    never defaulted: a made-up value would defeat the point of the rule, and
    a real one belongs to the person running this, not to the code.
    """
    if env_file is not None:
        load_dotenv(env_file)
    value = os.environ.get("SEC_USER_AGENT", "").strip()
    if not value or "@" not in value or "your.email@example.com" in value:
        raise MissingUserAgentError(
            "Set SEC_USER_AGENT to your name and contact email, for example "
            "'Jane Doe jane@company.com' (copy .env.example to .env). The SEC "
            "requires automated clients to identify themselves."
        )
    return value

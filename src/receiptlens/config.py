"""Settings read from environment variables (and an optional .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_WINDOWS_TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


@dataclass(frozen=True)
class Settings:
    ollama_base_url: str
    llm_model: str
    vlm_model: str
    ocr_lang: list[str]
    db_path: Path
    max_image_mb: float
    llm_timeout_s: float
    repair: bool
    tesseract_cmd: str | None


def get_settings() -> Settings:
    db_path = Path(os.getenv("RECEIPTLENS_DB_PATH", "data/receipts.db"))
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    return Settings(
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        llm_model=os.getenv("RECEIPTLENS_LLM_MODEL", "qwen2.5:3b"),
        vlm_model=os.getenv("RECEIPTLENS_VLM_MODEL", "gemma3:4b"),
        ocr_lang=[x.strip() for x in os.getenv("RECEIPTLENS_OCR_LANG", "en").split(",") if x.strip()],
        db_path=db_path,
        max_image_mb=float(os.getenv("RECEIPTLENS_MAX_IMAGE_MB", "15")),
        llm_timeout_s=float(os.getenv("RECEIPTLENS_LLM_TIMEOUT_S", "120")),
        repair=os.getenv("RECEIPTLENS_REPAIR", "1").lower() not in ("0", "false", "no"),
        tesseract_cmd=os.getenv("TESSERACT_CMD") or (_WINDOWS_TESSERACT if Path(_WINDOWS_TESSERACT).exists() else None),
    )

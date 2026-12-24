"""Configuration for the Stellar Fee Oracle FastAPI microservice."""
from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

FASTAPI_DIR = Path(__file__).resolve().parents[1]
AI_SERVICES_DIR = FASTAPI_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AI_SERVICE_", extra="ignore")

    app_name: str = "Stellar Fee Oracle ML Service"
    app_version: str = "0.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    model_artifact_path: Path = FASTAPI_DIR / "models" / "stellar_fee_model.joblib"
    model_metadata_path: Path = FASTAPI_DIR / "models" / "model_metadata.json"


settings = Settings()


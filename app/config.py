from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gcp_project_id: str
    bq_dataset: str = "spc_market_warehouse"
    bq_location: str = "US"
    gcp_credentials_path: str = "secrets/gcp-key.json"

    # Pillar 3: SEC EDGAR fair-access header
    sec_user_agent: str = "SPCMarketRAG/1.0 (research-contact@example.com)"

    # Pillar 4: One-flag portability ("developer" free tier vs "vertex" GCP enterprise)
    genai_backend: str = "developer"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gcp_vertex_location: str = "us-central1"

    beta_window: int = 60

    # Deployment guards
    allow_force_refresh: bool = True
    live_rag_rate_limit_per_hour: int = 12

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def credentials_file(self) -> Path:
        return Path(self.gcp_credentials_path).resolve()


settings = Settings()
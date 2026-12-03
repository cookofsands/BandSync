"""Environment-driven application settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="BANDSYNC_",
        case_sensitive=False,
        extra="ignore",
    )

    env: str = "development"
    database_url: str = "sqlite:///./data/app.db"
    data_dir: Path = Path("./data/sessions")
    analysis_config_path: Path = Path("./configs/analysis.json")
    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = 300
    max_concurrent_analyses: int = 1
    max_concurrent_separations: int = 1

    llm_enabled: bool = False
    # "auto" 优先 Ollama → 远程 → 模板；"ollama" 只走本地；"remote" 只走 OpenAI-compatible；
    # 任何请求中失败都会静默回落到模板，所以即使 enabled=true 也不会阻塞核心产品。
    llm_mode: str = "auto"  # "auto" | "ollama" | "remote"
    llm_ollama_host: str = "http://127.0.0.1:11434"
    llm_ollama_model: str = "qwen2.5:1.5b-instruct"
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_timeout_seconds: float = 30.0

    demucs_enabled: bool = False
    demucs_model_path: Path = Path("./data/pretrain/multi_stem_models/HTDemucs4_6stems.th")
    demucs_config_path: Path = Path("./vendor/msst/configs/HTDemucs4_6stems.th.yaml")
    demucs_device: str = "auto"  # "auto" | "cuda:N" | "mps" | "cpu"
    demucs_enable_zluda: bool = True
    demucs_batch_size: int | None = None
    demucs_num_overlap: int | None = None
    demucs_use_tta: bool = False
    demucs_output_format: str = "wav"  # "wav" | "flac"
    demucs_separations_dir: Path = Path("./data/separations")

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()

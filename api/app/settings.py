from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="allow")

    DOCS_PATH: Path
    INDEX_DIR: Path
    DOCS_WEB_URL: str
    EMB_MODEL: str

    LOCAL_BASE_URL: str
    LOCAL_MODEL: str
    LOCAL_API_KEY: str = "dummy"

    EXTERNAL_BASE_URL: str
    EXTERNAL_API_KEY: str
    EXTERNAL_MODEL: str

    MODEL_OLLAMA_ID: str
    MODEL_EXTERNAL_ID: str
    CHUNK_SIZE: int
    CHUNK_OVERLAP: int
    K: int
    PROMPT: str
    HF_HOME: str

    EXTERNAL_EMB_URL: str | None = None
    EXTERNAL_EMB_MODEL: str | None = None
    EXTERNAL_EMB_API_KEY: str | None = None
    YC_FOLDER_ID: str | None = None


app_config = AppConfig()  # pyright: ignore[reportCallIssue]

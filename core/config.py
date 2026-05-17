# Purpose: Loads environment-backed runtime settings for API, model, and vector database clients.

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and an optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_MODEL")

    chromadb_host: str = Field(default="localhost", alias="CHROMADB_HOST")
    chromadb_port: int = Field(default=8000, alias="CHROMADB_PORT")

    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5", alias="EMBEDDING_MODEL")
    embedding_dimension: int = Field(default=384, alias="EMBEDDING_DIMENSION")
    index_dir: str = Field(default="data/indexed", alias="INDEX_DIR")

    default_confidence: float = Field(default=0.64, alias="DEFAULT_CONFIDENCE")

    @property
    def chromadb_url(self) -> str:
        """Return the base URL for the configured ChromaDB service."""

        return f"http://{self.chromadb_host}:{self.chromadb_port}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings so every graph node sees the same runtime configuration."""

    return Settings()

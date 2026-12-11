from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str
    database_url: str = "postgresql+asyncpg://raguser:ragpassword@localhost:5432/ragdb"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    chat_model: str = "gemini-3.5-flash-lite"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()

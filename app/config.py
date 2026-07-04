from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env")

    redis_url: str = "redis://localhost:6379/0"
    database_url: str = "sqlite:///./transcriptions.db"
    storage_dir: str = "./storage"
    whisper_model: str = "medium"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    max_upload_mb: int = 200


settings = Settings()

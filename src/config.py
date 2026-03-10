from pydantic_settings import BaseSettings
from pydantic import Field
from functools import lru_cache
from typing import List


class Settings(BaseSettings):
    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://forge:forge@localhost:5432/imageforge",
        env="DATABASE_URL"
    )

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")

    # Object Storage
    s3_endpoint: str = Field(default="http://localhost:9000", env="S3_ENDPOINT")
    s3_access_key: str = Field(default="minioadmin", env="S3_ACCESS_KEY")
    s3_secret_key: str = Field(default="minioadmin", env="S3_SECRET_KEY")
    s3_bucket: str = Field(default="imageforge", env="S3_BUCKET")

    # ML Models
    model_cache_dir: str = Field(default="/data/model_cache", env="MODEL_CACHE_DIR")
    faiss_index_dir: str = Field(default="/data/faiss_indexes", env="FAISS_INDEX_DIR")
    embedding_batch_size: int = Field(default=64, env="EMBEDDING_BATCH_SIZE")

    # API
    api_secret_key: str = Field(default="change-in-production", env="API_SECRET_KEY")
    api_rate_limit: int = Field(default=60, env="API_RATE_LIMIT")
    api_max_upload_size_mb: int = Field(default=20, env="API_MAX_UPLOAD_SIZE_MB")
    allowed_extensions: str = Field(default="jpg,jpeg,png,webp", env="ALLOWED_EXTENSIONS")

    # Workers
    celery_worker_concurrency: int = Field(default=2, env="CELERY_WORKER_CONCURRENCY")
    celery_task_timeout: int = Field(default=300, env="CELERY_TASK_TIMEOUT")

    # Scoring thresholds
    face_match_threshold: float = Field(default=0.40, env="FACE_MATCH_THRESHOLD")
    definite_threshold: float = Field(default=0.75, env="DEFINITE_THRESHOLD")
    probable_threshold: float = Field(default=0.55, env="PROBABLE_THRESHOLD")
    possible_threshold: float = Field(default=0.40, env="POSSIBLE_THRESHOLD")
    face_instant_match: float = Field(default=0.60, env="FACE_INSTANT_MATCH")

    @property
    def allowed_extensions_list(self) -> List[str]:
        return [ext.strip().lower() for ext in self.allowed_extensions.split(",")]

    @property
    def max_upload_bytes(self) -> int:
        return self.api_max_upload_size_mb * 1024 * 1024

    class Config:
        env_file = ".env"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    return Settings()

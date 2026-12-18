"""
Central configuration. Everything tunable lives here, sourced from .env,
so you never hardcode a model name or path deep in the code.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    google_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"


    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    data_dir: str = "data/sample"
    index_dir: str = "data/index"

    top_k_retrieve: int = 20
    top_k_final: int = 4
    min_rerank_score: float = -2.0

    allowed_origins: str = "http://localhost:8501"  # comma-separated CORS origins

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")



settings = Settings()

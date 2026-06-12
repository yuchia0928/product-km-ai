from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: Optional[str] = Field(default=None, alias="OPENAI_API_KEY")
    openai_chat_model: str = Field(default="gpt-4.1-mini", alias="OPENAI_CHAT_MODEL")
    openai_embedding_model: str = Field(default="text-embedding-3-small", alias="OPENAI_EMBEDDING_MODEL")
    app_password: Optional[str] = Field(default=None, alias="APP_PASSWORD")

    chroma_collection_name: str = Field(default="product_km_chunks", alias="CHROMA_COLLECTION_NAME")
    chunk_size: int = Field(default=900, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    top_k: int = Field(default=6, alias="TOP_K")

    data_dir: Path = BASE_DIR / "data"
    raw_line_exports_dir: Path = BASE_DIR / "data" / "raw_line_exports"
    raw_blog_dir: Path = BASE_DIR / "data" / "raw_blog"
    catalog_pdfs_dir: Path = BASE_DIR / "data" / "catalog_pdfs"
    processed_dir: Path = BASE_DIR / "data" / "processed"
    review_needed_dir: Path = BASE_DIR / "data" / "review_needed"
    reports_dir: Path = BASE_DIR / "data" / "reports"
    vector_db_dir: Path = BASE_DIR / "vector_db"
    prompts_dir: Path = BASE_DIR / "prompts"


@lru_cache
def get_settings() -> Settings:
    return Settings()


KNOWLEDGE_COLUMNS = [
    "id",
    "source_type",
    "source_title",
    "source_url",
    "source_file",
    "source_page",
    "source_date",
    "product_category",
    "product_name",
    "model_no",
    "issue_type",
    "question",
    "answer",
    "content",
    "keywords",
    "reviewed",
    "confidential_level",
    "last_updated",
]


SOURCE_PRIORITY = {
    "reviewed_line": 1,
    "catalog_pdf": 2,
    "blog": 3,
    "line": 4,
}

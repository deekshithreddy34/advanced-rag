from functools import lru_cache

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict
)


class Settings(BaseSettings):

    # Application configuration
    APP_NAME: str = "Advanced RAG Platform"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    CORS_ORIGINS: list[str] = ["http://localhost:5173"]

    # Database configuration
    DATABASE_URL: str

    # LLM configuration
    OPENROUTER_API_KEY: str = ""
    LLM_MODEL: str = "qwen/qwen3.5-122b-a10b"

    LLM_BASE_URL: str = "https://openrouter.ai/api/v1"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 2048
    LLM_TIMEOUT_SECONDS: int = 90

    # Generation configuration
    MAX_CONTEXT_CHARACTERS: int = 20000

    # Document storage
    UPLOAD_DIR: str = "uploads"
    MAX_FILE_SIZE_MB: int = 25

    # Embedding configuration
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE: int = 32

    # Chunking configuration
    CHUNK_SIZE: int = 100
    CHUNK_OVERLAP: int = 25

    # Vector database configuration
    CHROMA_PERSIST_DIR: str = "chroma_data"
    CHROMA_COLLECTION_NAME: str = "rag_chunks_minilm"

    # Retrieval configuration
    RETRIEVAL_TOP_K: int = 10

    # Reranking configuration
    RERANK_MODEL: str = (
        "cross-encoder/ms-marco-MiniLM-L6-v2"
    )

    RERANK_BATCH_SIZE: int = 16
    RERANK_TOP_K: int = 3

    # Contextual retrieval configuration
    CONTEXTUAL_RETRIEVAL_ENABLED: bool = False
    CONTEXTUAL_MAX_DOCUMENT_CHARS: int = 20000
    CONTEXTUAL_MAX_TOKENS: int = 256
    CONTEXTUAL_MAX_PREFIX_WORDS: int = 50

    # HyDE configuration
    HYDE_ENABLED: bool = False
    HYDE_MAX_TOKENS: int = 512
    HYDE_MAX_WORDS: int = 100
    HYDE_TEMPERATURE: float = 0.1

    # Performance optimization

    BM25_CACHE_ENABLED: bool = True

    BM25_CACHE_MAX_ENTRIES: int = 8

    EMBEDDING_CACHE_ENABLED: bool = True

    EMBEDDING_CACHE_MAX_ENTRIES: int = 1024

    LLM_MAX_CONNECTIONS: int = 20

    LLM_MAX_KEEPALIVE_CONNECTIONS: int = 10

    LLM_KEEPALIVE_EXPIRY: float = 30.0

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


@lru_cache
def get_settings() -> Settings:

    return Settings()


settings = get_settings()

"""
Configuration settings for the RAG system.
"""
import os
from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None

    # LLM Settings
    llm_provider: str = "openai"  # "openai" or "anthropic"
    llm_model: str = "gpt-4o-mini"  # or "claude-3-haiku-20240307"

    # Embedding Settings
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    # Vector Store Settings
    vectordb_path: str = "./data/vectordb"
    collection_name: str = "transcripts"

    # Document Processing Settings
    chunk_size: int = 500
    chunk_overlap: int = 50

    # RAG Settings
    top_k: int = 5  # Number of relevant chunks to retrieve

    # Server Settings
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list = ["*"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

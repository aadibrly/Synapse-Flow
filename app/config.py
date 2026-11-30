from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
from pathlib import Path
import os

#gets teh root directory 
BASE_DIR = Path(__file__).resolve().parent.parent #__file__ returns the path of current python file 

class Settings(BaseSettings):
    OPENROUTER_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None
    GEMINI_API_KEY: Optional[str] = None
    NVIDIA_API_KEY: Optional[str] = None

    LANGCHAIN_TRACING_V2: bool = "True"
    LANGCHAIN_API_KEY: str = ""
    LANGCHAIN_PROJECT: str = "multi-agent-rag"

    CHROMA_PERSIST_DIR: str = "./chroma.db"
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    GROQ_FAST_MODEL: str = "openai/gpt-oss-20b"
    GROQ_SMART_MODEL: str = "qwen/qwen3.8-27b"

    NVIDIA_FAST_MODEL: str = "nvidia/nemotron-3.5-lightning-30b-a3b"
    NVIDIA_SMART_MODEL: str = "nvidia/nemotron-3-ultra-550b-a55b"

    GOOGLE_FAST_MODEL: str = "gemini-3.5-flash-lite"
    GOOGLE_SMART_MODEL: str = "gemini-3.8-flash"

    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore") #tells Pydantic where to look for apis

settings = Settings()

# Export LangSmith variables to os.environ so LangChain/LangGraph auto-tracing detects them
if settings.LANGCHAIN_TRACING_V2 and settings.LANGCHAIN_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = settings.LANGCHAIN_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = settings.LANGCHAIN_PROJECT
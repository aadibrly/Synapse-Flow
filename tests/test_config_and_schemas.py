import pytest
from pydantic import ValidationError

from app.config import Settings
from app.schemas.api_model import ChatRequest, ChatResponse


def test_settings_defaults():
    s = Settings(_env_file=None)
    assert isinstance(s.LANGCHAIN_TRACING_V2, bool)
    assert s.LANGCHAIN_TRACING_V2 is True
    assert s.LANGCHAIN_PROJECT == "multi-agent-rag"
    assert s.CHROMA_PERSIST_DIR == "./chroma.db"


def test_chat_request_defaults():
    req = ChatRequest(query="What is Synapse Flow?")
    assert req.thread_id == "default_session"
    assert req.bot_id == "default_bot"
    assert req.provider == "groq"
    assert req.active_tool == []


def test_chat_request_rejects_empty_query():
    with pytest.raises(ValidationError):
        ChatRequest(query="")


def test_chat_response_fields():
    resp = ChatResponse(
        thread_id="t1",
        route_taken="rag",
        final_answer="Test answer",
    )
    assert resp.sql_query is None
    assert resp.route_taken == "rag"

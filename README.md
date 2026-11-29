# 🧠 Synapse Flow — Multi-Agent RAG & SQL Assistant

[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2+-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain-ai.github.io/langgraph/)
[![LangChain](https://img.shields.io/badge/LangChain-1.5+-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pydantic](https://img.shields.io/badge/Pydantic-2.14+-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5+-FF6F00?style=for-the-badge)](https://www.trychroma.com/)
[![NVIDIA NIM](https://img.shields.io/badge/NVIDIA%20NIM-ChatNVIDIA-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://build.nvidia.com/)
[![Groq](https://img.shields.io/badge/Groq-API-F55036?style=for-the-badge)](https://groq.com/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-GenAI-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)

**Synapse Flow** is a modular MultiAgnet RetrievalAugmentedGeneration (RAG) and Text to SQL orchestration backend built with **FastAPI**, **LangGraph**, **ChromaDB**, and **Streamlit**. Incoming user queries are classified by a structured-output router agent and dispatched to a hybrid RAG pipeline, a read only SQL agent, or directly to a response synthesizer, with thread level conversation memory and multi provider LLM routing across **NVIDIA NIM**, **Groq**, and **Google Gemini**. (*OpenAi and other provider support will add soon...*)

---

## 📊 Implementation Status

| Feature / Module | Status | Details |
| :--- | :--- | :--- |
| FastAPI REST API (`app/main.py`) | **Implemented** | `GET /health` and `POST /chat` with Pydantic validation (`ChatRequest`, `ChatResponse`). |
| LangGraph Workflow (`app/core/graph.py`) | **Implemented** | Compiled `StateGraph` with `router`, `rag_agent`, `sql_agent`, `synthesizer`, and `MemorySaver` checkpointing. |
| Multi-Provider LLM Factory (`app/core/llm.py`) | **Implemented** | `get_llm()` initializes `nvidia`, `groq`, and `google_genai` via `init_chat_model`, with optional `verify_model()` checks. |
| Hybrid Retrieval (`app/services/retriver.py`) | **Implemented** | Combines ChromaDB dense search (`k=10`), `BM25Okapi` sparse scoring, and Reciprocal Rank Fusion (`k=60`). |
| Read-Only SQL Agent (`app/agents/sql_agent.py`, `app/services/db_connector.py`) | **Implemented** | Live SQLAlchemy schema inspection, `SELECT`/`WITH` validation, mutating-keyword blocking, 50-row cap, and 1-retry error recovery. |
| Document Ingestion (`app/services/ingestion.py`) | **Implemented** | Parses `.pdf`, `.docx`, `.txt`, and `.md` into bot-isolated ChromaDB collections (`bot_{bot_id}`). |
| Streamlit Chat UI (`ui/streamlit_app.py`) | **Implemented** | Interactive chat interface with session `thread_id`, provider selection, model override, SQL URI input, and SQL query expander. |
| Neural Reranking & Tool Execution | **In Progress** | NVIDIA NIM reranking hook (`retriver.py`) and built-in tool registry (`web_search`, `calculator`, `get_current_datetime`) are scaffolded for full graph wiring. |
| Evaluation & Test Suites (`evals/`, `tests/`) | **Planned** | Automated `ragas` evaluation pipelines and `pytest` integration tests. |

---

## 🏗️ System Architecture

The LangGraph state machine in `app/core/graph.py` compiles a `StateGraph(AgentState)` with an in-memory `MemorySaver` checkpointer keyed by `thread_id`.

```mermaid
flowchart TD
    START([START]) --> router["router (router_node)"]
    router -->|route == 'sql'| sql_agent["sql_agent (sql_agent_node)"]
    router -->|route == 'rag'| rag_agent["rag_agent (rag_agent_node)"]
    router -->|route == 'direct' or other| synthesizer["synthesizer (synthesizer_agent_node)"]
    sql_agent --> synthesizer
    rag_agent --> synthesizer
    synthesizer --> END([END])
```

1. **Router (`router_node`)**: Uses the `fast` tier model with `.with_structured_output(RouteDecision)` to rewrite the user query into a standalone prompt and select a route (`'rag'`, `'sql'`, `'tools'`, or `'direct'`). Deterministic guardrails fall back to `'direct'` when required tool parameters (such as `db_uri` or active tool flags) are not supplied.
2. **Conditional Edge (`router_query`)**: Dispatches `'sql'` to `sql_agent`, `'rag'` to `rag_agent`, and direct/conversational queries to `synthesizer`.
3. **Synthesizer (`synthesizer_agent_node`)**: Uses the `smart` tier model to generate the final `AIMessage` and `final_answer` grounded in either `sql_query`/`sql_result` (for `route == "sql"`) or `retrived_docs`.

---

## ⚙️ Core Components

### 🚀 1. FastAPI Backend (`app/main.py` & `app/schemas/api_model.py`)
- **`GET /health`**: Lightweight liveness probe returning `{"status": "ok"}`.
- **`POST /chat`**: Validates `ChatRequest`, constructs `initial_state`, invokes `agent_graph.ainvoke(initial_state, config={"configurable": {"thread_id": payload.thread_id}})`, and returns `ChatResponse` (`thread_id`, `route_taken`, `final_answer`, `sql_query`).

### 🔍 2. Hybrid Retrieval (`app/services/retriver.py`)
`hybrid_retriver(query, bot_id="default", top_k=4)` combines dense vector search and lexical keyword matching:
- **Dense Search**: Queries the bot's ChromaDB collection (`bot_{bot_id}`) via `similarity_search(query, k=10)`.
- **Sparse Search (`BM25Okapi`)**: Fetches stored documents and metadata from the Chroma collection, tokenizes text, scores with `BM25Okapi`, and retains chunks with positive relevance scores.
- **Reciprocal Rank Fusion (RRF)**: Fuses dense and sparse rankings using `1.0 / (60 + rank + 1)` and selects the top candidates before returning the top `top_k` results.

### 📄 3. Document Ingestion (`app/services/ingestion.py`)
- `injest_file(file_path, bot_id="default")` loads `.pdf` (`PyPDFLoader`), `.docx` (`Docx2txtLoader`), and `.txt` / `.md` (`TextLoader`, UTF-8).
- Splits documents using `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)`.
- Attaches `source`, `bot_id`, and `chunk_id` metadata and persists chunks into a bot-isolated ChromaDB collection (`bot_{bot_id}`) at `CHROMA_PERSIST_DIR` (`./chroma.db`).

### 🗄️ 4. Read-Only SQL Pipeline (`app/agents/sql_agent.py` & `app/services/db_connector.py`)
- **Connection Pooling**: `get_db_engine(db_uri)` caches SQLAlchemy engines with `pool_pre_ping=True` and validates connectivity with `SELECT 1`.
- **Schema Introspection**: `get_schema_summary(db_uri)` inspects table names, column names, and column types for the LLM prompt.
- **Query Generation & Retry**: `sql_agent_node` prompts the `smart` model for a single raw `SELECT` query, executes it, and performs 1 automated retry with the database error message if execution fails.
- **Security Guardrails**: `execute_readonly_sql()` strips trailing semicolons, enforces a `SELECT` or `WITH` prefix, blocks mutating SQL keywords via regex, and caps output at 50 rows formatted as a pipe-delimited table.

---

## ⚡ NVIDIA NIM Integration

Synapse Flow integrates **NVIDIA NIM hosted inference APIs** (`https://integrate.api.nvidia.com/v1`) through LangChain's native `ChatNVIDIA` integration (`langchain-nvidia-ai-endpoints`), initialized centrally in `get_llm()` (`app/core/llm.py`) alongside Groq (`groq`) and Google Gemini (`google_genai`):

- **Centralized Initialization**: `get_llm()` calls `langchain.chat_models.init_chat_model(..., model_provider="nvidia", api_key=settings.NVIDIA_API_KEY, base_url="https://integrate.api.nvidia.com/v1", temperature=temperature)` when `provider == "nvidia"`.
- **Role-Based Tiering**:
  - `role="fast"` (used by `router_node` and `rag_agent_node`): defaults to `nvidia/nemotron-3.5-lightning-30b-a3b`.
  - `role="smart"` (used by `sql_agent_node` and `synthesizer_agent_node`): defaults to `nvidia/nemotron-3-ultra-550b-a55b`.
- **Live Model Verification**: When `validate=True`, `verify_model()` queries `https://integrate.api.nvidia.com/v1/models` to confirm the requested model ID is available before invocation.
- **LangGraph Orchestration**: Every node in `app/core/graph.py` resolves its LLM dynamically from `get_llm()` using the request's `provider` and `model_override` fields in `AgentState`.
- **Hosted Embeddings**: `get_embeddings()` in `app/services/ingestion.py` targets `https://integrate.api.nvidia.com/v1` with `NVIDIA_API_KEY` and `BAAI/bge-small-en-v1.5`.

---

## 📁 Project Structure & Supported Integrations

### 🌳 Repository Tree

```text
synapse-flow/
├── app/
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── rag_agent.py          # Hybrid RAG retrieval & relevance grading node
│   │   ├── router.py             # Structured-output routing & query rewriting node
│   │   ├── sql_agent.py          # Read-only Text-to-SQL generation & retry node
│   │   └── synthesizer.py        # Final answer synthesis node
│   ├── core/
│   │   ├── __init__.py
│   │   ├── graph.py              # LangGraph StateGraph definition & MemorySaver
│   │   ├── llm.py                # Multi-provider get_llm() & verify_model()
│   │   └── state.py              # AgentState(MessagesState) schema
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── api_model.py          # FastAPI ChatRequest & ChatResponse models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── db_connector.py       # SQLAlchemy engine cache, schema inspector, read-only executor
│   │   ├── ingestion.py          # Document loaders, chunking, and ChromaDB indexing
│   │   └── retriver.py           # Dense + BM25Okapi + RRF hybrid retriever
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── builtin_tools.py      # DuckDuckGo web_search & AST calculator tools
│   │   ├── custom_tools.py       # get_current_datetime UTC tool
│   │   └── registry.py           # TOOL_CATALOG & dynamic tool activation helpers
│   ├── __init__.py
│   ├── config.py                 # Pydantic BaseSettings & model defaults
│   └── main.py                   # FastAPI application entrypoint
├── evals/                        # Ragas evaluation suite
├── src/
│   └── multi_agent_rag/
│       └── __init__.py           # Internal package namespace
├── tests/                        # Pytest test suite
├── ui/
│   └── streamlit_app.py          # Streamlit chat frontend
├── .env.examples                 # Example environment variables
├── .gitignore
├── .python-version               # 3.13
├── LICENSE                       # MIT License
├── pyproject.toml                # uv / PEP 621 project metadata & dependencies
├── requirements.txt
└── uv.lock
```

### 📑 Supported Document Formats (`app/services/ingestion.py`)
- `.pdf` (`PyPDFLoader`)
- `.docx` (`Docx2txtLoader`)
- `.txt`, `.md` (`TextLoader`, UTF-8)

### 🤖 Default Models & Vector Settings (`app/config.py`)

| Setting | Default Value |
| :--- | :--- |
| `GROQ_FAST_MODEL` | `openai/gpt-oss-20b` |
| `GROQ_SMART_MODEL` | `openai/gpt-oss-120b` |
| `NVIDIA_FAST_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` |
| `NVIDIA_SMART_MODEL` | `nvidia/nemotron-3-ultra-550b-a55b` |
| `GOOGLE_FAST_MODEL` | `gemini-3.5-flash-lite` |
| `GOOGLE_SMART_MODEL` | `gemini-3.8-flash` |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| `CHROMA_PERSIST_DIR` | `./chroma.db` |

---

## 🛠️ Setup & Installation

### 📋 Prerequisites
- Python **3.13+** (`.python-version` is set to `3.13`)
- [uv](https://docs.astral.sh/uv/) package manager

### 📥 1. Clone & Install Dependencies

```bash
git clone [https://github.com/aadibrly/synapse-flow.git](https://github.com/aadibrly/synapse-flow.git)
cd synapse-flow
uv sync
```

### 🔑 2. Configure Environment Variables

Create a `.env` file in the project root based on `.env.examples` (never commit real API keys):

```env
GROQ_API_KEY=your_groq_key_here
NVIDIA_API_KEY=your_nvidia_api_key_here
GEMINI_API_KEY=your_google_ai_studio_key_here

LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key_here
LANGCHAIN_PROJECT=synapse-flow
```

### 🖥️ 3. Run the FastAPI Backend

```bash
uv run uvicorn app.main:app --reload 
```

Interactive Swagger API documentation is available at:
- **Swagger UI**: `http://localhost:8000/docs`

### 🎨 4. Run the Streamlit Frontend

In a separate terminal:

```bash
uv run streamlit run ui/streamlit_app.py
```

---

## 📡 API Documentation

### 💚 `GET /health`

Returns service liveness status.

**Response (`200 OK`):**
```json
{
  "status": "ok"
}
```

### 💬 `POST /chat`

Invokes the LangGraph multi-agent workflow for a given query and `thread_id`.

**Request Body (`ChatRequest`):**

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `query` | `str` | *(required, min_length=1)* | User's question or prompt |
| `thread_id` | `str` | `"default_session"` | Conversation session ID for `MemorySaver` |
| `bot_id` | `str` | `"default_bot"` | Bot identifier for ChromaDB collection isolation |
| `system_prompt` | `str \| null` | `null` | Optional custom system prompt override |
| `provider` | `str` | `"groq"` | LLM provider (`"groq"`, `"nvidia"`, `"gemini"` / `"google"` / `"google_genai"`) |
| `model_override` | `str \| null` | `null` | Specific model name override |
| `active_tool` | `list[str]` | `[]` | List of enabled tool names (e.g., `["rag_search", "web_search", "calculator"]`) |
| `db_uri` | `str \| null` | `null` | SQLAlchemy database URI for SQL queries |

**Response Body (`ChatResponse`):**

| Field | Type | Description |
| :--- | :--- | :--- |
| `thread_id` | `str` | Session thread ID |
| `route_taken` | `str` | Route selected by `router_node` (or `"unknown"`) |
| `final_answer` | `str` | Synthesized response |
| `sql_query` | `str \| null` | Executed SQL query when the SQL route ran |

**Example `curl` Request:**

```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How many active users signed up this month?",
    "thread_id": "demo-session-1",
    "bot_id": "default_bot",
    "provider": "nvidia",
    "active_tool": ["rag_search"],
    "db_uri": "sqlite:///./sample.db"
  }'
```

---

## 🗺️ Future Improvements

- Add a FastAPI document upload endpoint (`POST /ingest`) and Streamlit file uploader wired to `injest_file()`.
- Wire a dedicated LangGraph `ToolNode` into `app/core/graph.py` to execute `web_search`, `calculator`, and `get_current_datetime`.
- Enable NVIDIA NIM cloud reranking in `app/services/retriver.py` alongside OpenRouter provider routing in `app/core/llm.py`.
- Implement `ragas` evaluation pipelines in `evals/` and unit/integration tests in `tests/`.
- Replace in-memory `MemorySaver` with a persistent SQLite/PostgreSQL checkpointer for multi-session durability.

---

## 📜 License

This project is licensed under the [MIT License](LICENSE).

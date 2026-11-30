# note : - if you wanna add this bot to ur costom frontend u can ignore this 
# but make sure you pass thread_id to the fast api  

import uuid
import requests
import streamlit as st

API_URL = "http://localhost:8000/chat"
INGEST_URL = "http://localhost:8000/ingest"
BOT_ID = "default_bot"

st.set_page_config(page_title="Synapse~Flow~Assistant", layout="centered")
st.title("Synapse Flow")

# thread id generation
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    st.caption(f"Session ID: `{st.session_state.thread_id}`")

    if st.button("+ New Chat"):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

    provider = st.selectbox("LLM Provider", ["openrouter", "groq", "gemini", "nvidia"])
    model_override = st.text_input("Model Override (optional)", placeholder="e.g. llama-3.3-70b-versatile")
    db_uri = st.text_input("SQL Database URI (optional)", placeholder="sqlite:///./sample.db")
    system_prompt = st.text_area("Custom System Prompt (optional)", placeholder="e.g. You are a fitness Coach.")

    st.divider()
    st.subheader("Tools")
    enable_rag = st.checkbox("RAG Document Search", value=True)
    enable_web = st.checkbox("Web Search", value=True)
    enable_calc = st.checkbox("Calculator", value=True)

    st.divider()
    st.subheader("Knowledge Base")
    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "docx", "txt", "md"],
    )
    if uploaded_file is not None and st.button("Index Document"):
        with st.spinner("Indexing into ChromaDB..."):
            try:
                ingest_res = requests.post(
                    INGEST_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            uploaded_file.type,
                        )
                    },
                    data={"bot_id": BOT_ID},
                    timeout=60,
                )
                if ingest_res.ok:
                    ingest_data = ingest_res.json()
                    st.success(
                        f"Indexed {ingest_data['filename']} ({ingest_data['chunks_indexed']} chunks)"
                    )
                else:
                    st.error(f"Upload failed: {ingest_res.text}")
            except requests.exceptions.RequestException as err:
                st.error(f"Upload error: {err}")

# Chat history rendering
for msg in st.session_state.messages:
    avatar = "😶" if msg["role"] == "user" else "🙂"
    with st.chat_message(msg["role"], width="content", avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("sql_query"):
            with st.expander("Generated Sql Query"):
                st.code(msg["sql_query"], language="sql")

# Chat input box
prompt = st.chat_input("Ask Flow")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", width="content", avatar="😶"):
        st.markdown(prompt)

    active_tools = []
    if enable_rag:
        active_tools.append("rag_search")
    if enable_web:
        active_tools.append("web_search")
    if enable_calc:
        active_tools.append("calculator")

    payload = {
        "query": prompt,
        "thread_id": st.session_state.thread_id,
        "bot_id": BOT_ID,
        "provider": provider,
        "model_override": model_override.strip() or None,
        "active_tool": active_tools,
        "db_uri": db_uri.strip() or None,
        "system_prompt": system_prompt.strip() or None,
    }

    with st.chat_message("ai", width="content", avatar="🙂"):
        with st.spinner("Using Brain...."):
            try:
                response = requests.post(API_URL, json=payload, timeout=60)
                response.raise_for_status()
                data = response.json()

                answer = data.get("final_answer", "")
                route = data.get("route_taken", "unknown")
                sql_query = data.get("sql_query")
                meta_text = f"Route: `{route.upper()}` | Provider: `{provider}`"

                st.markdown(answer)
                st.caption(meta_text)

                if sql_query:
                    with st.expander("Generated SQL Query"):
                        st.code(sql_query, language="sql")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "meta": meta_text,
                    "sql_query": sql_query,
                })
            except requests.exceptions.RequestException as exe:
                st.error(f"API ERROR: {exe}")
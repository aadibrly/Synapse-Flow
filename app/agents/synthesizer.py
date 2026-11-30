from langchain_core.messages import AIMessage, SystemMessage, HumanMessage, ToolMessage
from app.core.llm import get_llm
from app.core.state import AgentState


def synthesizer_agent_node(state: AgentState) -> dict:
    """Synthesize the final natural-language response from RAG, SQL, Tools, or Direct chat."""
    query = state.get("rewritten_query") or state["messages"][-1].content
    route = state.get("route", "direct")
    custom_prompt = state.get("system_prompt")

    retrived_docs = state.get("retrived_docs", [])
    sql_query = state.get("sql_query", "")
    sql_result = state.get("sql_result", "")

    llm = get_llm(
        role="smart",
        provider=state.get("provider", "groq"),
        model_override=state.get("model_override"),
    )

    if route == "sql":
        context_block = (
            f"Executed SQL query:\n{sql_query}\n\n"
            f"Database Result:\n{sql_result}\n"
        )
        system_msg = (
            custom_prompt
            or "You are a helpful data analyst assistant. Answer the user's question "
            "clearly and concisely using ONLY the provided SQL query results. "
            "Do not invent numbers or mention internal database errors unless no data was returned."
        )
        human_prompt = f"User prompt: {query}\n\n{context_block}"
        messages = [SystemMessage(content=system_msg), HumanMessage(content=human_prompt)]

    elif route == "rag":
        formatted_doc = (
            "\n\n--\n\n".join(doc["content"] for doc in retrived_docs)
            if retrived_docs
            else "No relevant document found"
        )
        context_block = f"Retrieved Knowledge Base Context:\n{formatted_doc}"
        system_msg = (
            custom_prompt
            or "You are a helpful knowledge assistant. Answer the user's question "
            "accurately using ONLY the provided context. If the context does not "
            "contain the answer, state that clearly instead of guessing."
        )
        human_prompt = f"User prompt: {query}\n\n{context_block}"
        messages = [SystemMessage(content=system_msg), HumanMessage(content=human_prompt)]

    elif route == "tools":
        tool_outputs = [
            msg.content for msg in state["messages"] if isinstance(msg, ToolMessage)
        ]
        tool_context = (
            state.get("tool_result")
            or ("\n\n".join(tool_outputs) if tool_outputs else "No tool output returned.")
        )
        system_msg = (
            custom_prompt
            or "You are Synapse Flow, a helpful AI assistant. Use the live tool results "
            "below to answer the user's question accurately and concisely."
        )
        human_prompt = f"User prompt: {query}\n\nTool Results:\n{tool_context}"
        messages = [SystemMessage(content=system_msg), HumanMessage(content=human_prompt)]

    else:
        # 'direct' route: normal conversation using full chat history without RAG restrictions
        system_msg = custom_prompt or "You are Synapse Flow, a helpful and concise AI assistant."
        messages = [SystemMessage(content=system_msg)] + state["messages"]

    response = llm.invoke(messages)

    return {
        "messages": [AIMessage(content=response.content)],
        "final_answer": response.content,
    }
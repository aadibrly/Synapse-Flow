from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from pathlib import Path
import tempfile
import shutil

from app.core.graph import agent_graph
from app.schemas.api_model import ChatRequest, ChatResponse
from app.services.ingestion import injest_file
import traceback

#fast api object initilisation
app = FastAPI(title="Multi Agent Rag And SQl API", version="1.0.0")

@app.get("/health")
async def health_check():
    return {"status":"ok"}

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    try:
        config: RunnableConfig={"configurable":{"thread_id":payload.thread_id}}

        initial_state = {
            "messages" : [HumanMessage(content=payload.query)],
            "bot_id" : payload.bot_id,
            "system_prompt" : payload.system_prompt,
            "provider" : payload.provider,
            "model_override" : payload.model_override,
            "active_tools" : payload.active_tool,
            "db_uri" : payload.db_uri
        }
        #the above dict will pass inside the invoke agent graph
        result = await agent_graph.ainvoke(initial_state, config=config)

        return ChatResponse(
            thread_id= payload.thread_id,
            route_taken= result.get("route", "unknown"),
            final_answer = result.get("final_answer", ""),
            sql_query=result.get("sql_query")
        )
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/ingest")
async def ingest_document(file: UploadFile= File(...),
                          bot_id: str = Form("default_bot"),):
    suffix = Path(file.filename or "upload.txt").suffix
    with tempfile.NamedTemporaryFile(delete = False, suffix=suffix) as temp:
        shutil.copyfileobj(file.file, temp)
        tmp_path = temp.name

    try:
        chunks = injest_file(tmp_path, bot_id=bot_id)
        return {
            "status": "ok",
            "filename": file.filename,
            "bot_id": bot_id,
            "chunks_indexed": chunks,
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        Path(tmp_path).unlink(missing_ok=True)
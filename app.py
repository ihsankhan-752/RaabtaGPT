from dotenv import load_dotenv
import os
import certifi

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

import json
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from langchain_core.messages import AIMessageChunk, HumanMessage
from pydantic import BaseModel

from agent import get_agent
from db import (
    create_or_update_conversation,
    get_chat_history,
    init_db,
    list_conversation,
    save_chat_message,
)
from rag import add_document_to_rag
from tools import set_current_thread_id

app = FastAPI()
templates = Jinja2Templates(directory="templates")

Path("uploads").mkdir(exist_ok=True)
Path("data").mkdir(exist_ok=True)

init_db()


class ChatRequest(BaseModel):
    message: str
    thread_id: str
    model: str | None = "gemini-3.5-flash-lite"


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/conversations")
async def conversations():
    items = list_conversation()

    return {
        "conversations": [
            {
                "thread_id": item.thread_id,
                "title": item.title,
                "created_at": item.created_at.isoformat(),
                "updated_at": item.updated_at.isoformat(),
            }
            for item in items
        ]
    }


@app.get("/history/{thread_id}")
async def history(thread_id: str):
    messages = get_chat_history(thread_id)

    return {
        "messages": [
            {
                "role": msg.role,
                "content": msg.content,
            }
            for msg in messages
        ]
    }


@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    thread_id: str = Form(...),
):
    try:
        file_name = Path(file.filename).name
        file_path = Path("uploads") / f"{uuid.uuid4().hex}_{file_name}"

        content = await file.read()
        file_path.write_bytes(content)

        create_or_update_conversation(thread_id)
        result = add_document_to_rag(str(file_path), thread_id)

        return {
            "status": "success",
            "filename": file_name,
            "chunks": result["chunks"],
            "thread_id": thread_id,
        }
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": f"Upload failed: {str(e)}"},
        )

@app.post("/chat")
async def chat(req: ChatRequest):
    thread_id = req.thread_id
    user_message = req.message.strip()

    if not user_message:
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty."},
        )

    create_or_update_conversation(thread_id, first_message=user_message)
    save_chat_message(thread_id, "user", user_message)
    set_current_thread_id(thread_id)

    agent = get_agent(req.model)
    config = {"configurable": {"thread_id": thread_id}}

    def event_stream():
        full_response = ""

        try:
            for chunk, metadata in agent.stream(
                {"messages": [HumanMessage(content=user_message)]},
                config=config,
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk) and chunk.content:
                    if isinstance(chunk.content, str):
                        text = chunk.content
                    elif isinstance(chunk.content, list):
                        text = "".join(
                            part.get("text", "") if isinstance(part, dict) else str(part)
                            for part in chunk.content
                        )
                    else:
                        text = ""

                    if text:
                        full_response += text
                        yield f"data: {json.dumps({'token': text})}\n\n"

            if full_response:
                save_chat_message(thread_id, "assistant", full_response)

            yield f"data: {json.dumps({'done': True})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
    )
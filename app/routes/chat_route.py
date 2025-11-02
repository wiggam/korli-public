# app/routes/chat_route.py
from __future__ import annotations

from typing import AsyncGenerator, Dict, Any, Optional
from fastapi import APIRouter, Request, HTTPException, status, Depends, Body
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uuid

router = APIRouter()

# ---------- Pydantic model ----------

class ChatInput(BaseModel):
    thread_id: Optional[str] = Field(None, description="Stable thread/session identifier")
    message: Optional[str] = Field(None, description="User message; omit on first turn to initialize")

    # Initialization params used by initialize_state in your graph
    student_level: Optional[str] = None
    foreign_language: Optional[str] = None
    native_language: Optional[str] = None

    # Optional extras
    tutor_gender: Optional[str] = Field(None, pattern="^(male|female)$")
    student_gender: Optional[str] = Field(None, pattern="^(male|female)$")

# ---------- Dependencies ----------

def get_graph(request: Request):
    """Dependency: fetch the compiled, checkpointer-attached graph from app.state."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized")
    return graph

def validate_init(body: ChatInput = Body(...)) -> ChatInput:
    """
    Dependency: enforce validation rules:
    1. First turn (no thread_id + no message): requires student_level, foreign_language, native_language
    2. Subsequent turns (with thread_id): requires a non-empty message
    """
    # Check if message is effectively empty (None or empty string)
    has_message = body.message is not None and body.message.strip() != ""
    
    # Case 1: First turn (initialization) - no thread_id, no message
    if not body.thread_id and not has_message:
        missing = [
            name for name, val in [
                ("student_level", body.student_level),
                ("foreign_language", body.foreign_language),
                ("native_language", body.native_language),
            ] if not val
        ]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required initialization fields for first turn: {', '.join(missing)}",
            )
    
    # Case 2: Subsequent turn (with thread_id) - must have a message
    elif body.thread_id and not has_message:
        raise HTTPException(
            status_code=422,
            detail="Message is required for subsequent requests (when thread_id is provided)",
        )
    
    return body

# ---------- Helpers ----------

def _new_thread_id() -> str:
    return str(uuid.uuid4())

def _build_state(body: ChatInput) -> Dict[str, Any]:
    """
    Build the graph state payload for LangGraph invocation.
    
    Only includes fields that are explicitly provided. Fields with the 
    preserve_existing reducer (student_level, languages, etc.) will be 
    automatically loaded from the checkpoint when a thread_id is provided.
    
    This means:
    - First request: Provide all initialization fields
    - Subsequent requests: Only provide the message, other fields are retrieved from checkpoint
    """
    state: Dict[str, Any] = {}
    if body.message is not None:
        state["messages"] = [{"role": "user", "content": body.message}]
    if body.student_level is not None:
        state["student_level"] = body.student_level
    if body.foreign_language is not None:
        state["foreign_language"] = body.foreign_language.lower().capitalize()
    if body.native_language is not None:
        state["native_language"] = body.native_language.lower().capitalize()
    if body.tutor_gender is not None:
        state["tutor_gender"] = body.tutor_gender
    if body.student_gender is not None:
        state["student_gender"] = body.student_gender
    return state

# ---------- Routes ----------

@router.post("/chat/invoke", status_code=status.HTTP_200_OK)
async def chat_invoke(
    body: ChatInput = Depends(validate_init),
    graph = Depends(get_graph),
):
    thread_id = body.thread_id or _new_thread_id()
    state = _build_state(body)
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = await graph.ainvoke(state, config=config)
        return {"thread_id": thread_id, "result": result}
    except Exception as e:
        # Log full error details for debugging
        import traceback
        print(f"Graph invoke error: {type(e).__name__}: {e}")
        print(traceback.format_exc())
        error_detail = f"Graph invoke failed: {type(e).__name__}: {str(e) or 'Unknown error'}"
        raise HTTPException(status_code=500, detail=error_detail) from e


@router.post("/chat/stream")
async def chat_stream(
    body: ChatInput = Depends(validate_init),
    graph = Depends(get_graph),
):
    thread_id = body.thread_id or _new_thread_id()
    state = _build_state(body)
    config = {"configurable": {"thread_id": thread_id}}

    async def event_generator() -> AsyncGenerator[str, None]:
        yield f": thread_id {thread_id}\n\n"
        try:
            async for ev in graph.astream_events(state, config=config, version="v2"):
                yield f"data: {ev}\n\n"
        except Exception as e:
            # Log full error details for debugging
            import traceback
            print(f"Graph stream error: {type(e).__name__}: {e}")
            print(traceback.format_exc())
            error_msg = str(e) or 'Unknown error'
            yield f"data: {{\"error\": \"{type(e).__name__}: {error_msg}\"}}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )

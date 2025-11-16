# app/routes/chat_route.py
from __future__ import annotations

from typing import AsyncGenerator, Dict, Any, Optional
from fastapi import (
    APIRouter,
    Request,
    HTTPException,
    status,
    Depends,
    Body,
    File,
    UploadFile,
    Form,
)
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError
import uuid, json

from app.interfaces import consolidated_stream, non_streaming_presenter
from app.services.audio.openai_audio import transcribe_audio
from app.routes.config import _MAX_AUDIO_BYTES
from app.services.language_validation import get_language_code

router = APIRouter()

# ---------- Models ----------

class ChatInput(BaseModel):
    thread_id: Optional[str] = Field(None, description="Stable thread/session identifier")
    message: Optional[str] = Field(None, description="User message; omit on first turn to initialize")
    stream: bool = Field(False, description="Whether to stream the response")

    # Initialization params used by initialize_state in your graph
    foreign_language: str = Field(..., description="Foreign language full name, e.g. 'Russian'")
    native_language: Optional[str] = None
    student_level: Optional[str] = None

    # Optional extras
    tutor_gender: Optional[str] = Field(None, pattern="^(male|female)$")
    student_gender: Optional[str] = Field(None, pattern="^(male|female)$")


class VoiceChatMetadata(BaseModel):
    """
    Metadata accompanying a voice message. This is expected to arrive as JSON,
    passed in a multipart field named 'meta'. Only the audio file itself is multipart.
    """
    thread_id: Optional[str] = None
    stream: bool = False

    # Initialization params (first turn)
    foreign_language: str = Field(..., description="Foreign language full name, e.g. 'Russian'")
    native_language: Optional[str] = None
    student_level: Optional[str] = None

    # Optional extras
    tutor_gender: Optional[str] = Field(None, pattern="^(male|female)$")
    student_gender: Optional[str] = Field(None, pattern="^(male|female)$")


# ---------- Dependencies ----------

def get_graph(request: Request):
    """Fetch the compiled, checkpointer-attached graph from app.state."""
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        raise HTTPException(status_code=503, detail="Graph not initialized")
    return graph

def get_app_resources(request: Request):
    """Fetch all app resources (sessions, langfuse client, langfuse handler) from app.state."""
    return {
        "langfuse_client": getattr(request.app.state, "langfuse_client", None),
        "langfuse_handler": getattr(request.app.state, "langfuse_handler", None),
        "openai_session": getattr(request.app.state, "openai_session", None),
        "supabase_session": getattr(request.app.state, "supabase_session", None),
    }


def validate_init(body: ChatInput = Body(...)) -> ChatInput:
    """
    Enforce validation rules:
      1) First turn (no thread_id + no message): requires student_level, foreign_language, native_language
      2) Subsequent turns (with thread_id): requires a non-empty message
    """
    has_message = body.message is not None and body.message.strip() != ""

    # Always require foreign_language
    if not body.foreign_language:
        raise HTTPException(status_code=422, detail="foreign_language is required")

    # Case 1: first turn init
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

    # Case 2: follow-up must include a message
    elif body.thread_id and not has_message:
        raise HTTPException(
            status_code=422,
            detail="Message is required for subsequent requests (when thread_id is provided)",
        )

    return body


# ---------- Helpers ----------

def _new_thread_id() -> str:
    return str(uuid.uuid4())


def _build_state_from_fields(
    *,
    foreign_language: str,
    message: Optional[str] = None,
    student_level: Optional[str] = None,
    native_language: Optional[str] = None,
    tutor_gender: Optional[str] = None,
    student_gender: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Single canonical state builder used by BOTH text and voice routes.
    Voice route simply sets message=transcript; everything else is identical.
    """
    state: Dict[str, Any] = {}
    if message is not None and message.strip() != "":
        state["messages"] = [{"role": "user", "content": message}]
    if student_level is not None:
        state["student_level"] = student_level
    if foreign_language is not None:
        state["foreign_language"] = foreign_language.lower().capitalize()
    if native_language is not None:
        state["native_language"] = native_language.lower().capitalize()
    if tutor_gender is not None:
        state["tutor_gender"] = tutor_gender
    if student_gender is not None:
        state["student_gender"] = student_gender
    return state

# ---------- Routes ----------

@router.post("/chat/text", status_code=status.HTTP_200_OK)
async def chat_text(
    request: Request,
    body: ChatInput = Depends(validate_init),
    graph = Depends(get_graph),
):
    thread_id = body.thread_id or _new_thread_id()
    state = _build_state_from_fields(
        message=body.message,
        student_level=body.student_level,
        foreign_language=body.foreign_language,
        native_language=body.native_language,
        tutor_gender=body.tutor_gender,
        student_gender=body.student_gender,
    )
    
    # Get app resources and pass through config
    app_resources = get_app_resources(request)
    
    # Extract langfuse_handler for callbacks, keep others in configurable
    langfuse_handler = app_resources.pop("langfuse_handler", None)
    config = {
        "configurable": {
            "thread_id": thread_id,
            **app_resources
        }
    }
    
    # Add callbacks if langfuse_handler is available
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]

    # Streaming
    if body.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            yield f": thread_id {thread_id}\n\n"
            async with consolidated_stream(graph, state, config) as events:
                async for chunk in events:
                    yield chunk

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # Non-streaming
    try:
        result = await graph.ainvoke(state, config=config)
        return non_streaming_presenter(result, thread_id)
    except Exception as e:
        import traceback
        print(f"Graph invoke error: {type(e).__name__}: {e}")
        print(traceback.format_exc())
        error_detail = f"Graph invoke failed: {type(e).__name__}: {str(e) or 'Unknown error'}"
        raise HTTPException(status_code=500, detail=error_detail) from e


@router.post("/chat/voice", status_code=status.HTTP_200_OK)
async def chat_voice(
    request: Request,
    audio_file: Optional[UploadFile] = File(
        None, description="Audio file (webm/mp3/wav); omit on first turn to initialize"
    ),
    thread_id: Optional[str] = Form(None, description="Stable conversation thread ID"),
    stream: bool = Form(False, description="Whether to stream the response via SSE"),
    foreign_language: str = Form(..., description="Foreign language full name, e.g. 'Russian'"),
    native_language: Optional[str] = Form(None, description="Native language full name, e.g. 'English'"),
    student_level: Optional[str] = Form(None, description="CEFR level, e.g. A1, B2, etc."),
    tutor_gender: Optional[str] = Form(None, description="Tutor gender (male/female)"),
    student_gender: Optional[str] = Form(None, description="Student gender (male/female)"),
    graph = Depends(get_graph),
):
    """
    Voice chat endpoint (Swagger-friendly):

    - **Initialization turn:** Omit `thread_id` and optionally omit `audio_file`.
      Provide `student_level`, `foreign_language`, and `native_language`.
    - **Follow-up turn:** Provide `thread_id` and an `audio_file`.
      The audio is transcribed and used as the message.
    """

    # Reconstruct VoiceChatMetadata object
    metadata = VoiceChatMetadata(
        thread_id=thread_id,
        stream=stream,
        student_level=student_level,
        foreign_language=foreign_language,
        native_language=native_language,
        tutor_gender=tutor_gender,
        student_gender=student_gender,
    )
    thread_id = metadata.thread_id or _new_thread_id()
    has_audio = audio_file is not None

    # ---- Handle first-turn init (no audio) ----
    if not metadata.thread_id and not has_audio:
        missing = [
            name for name, val in [
                ("student_level", metadata.student_level),
                ("foreign_language", metadata.foreign_language),
                ("native_language", metadata.native_language),
            ] if not val
        ]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"Missing required initialization fields for first turn: {', '.join(missing)}",
            )

        state = _build_state_from_fields(
            message=None,
            student_level=metadata.student_level,
            foreign_language=metadata.foreign_language,
            native_language=metadata.native_language,
            tutor_gender=metadata.tutor_gender,
            student_gender=metadata.student_gender,
        )
        print(f"state: {state}")
        
        # Get app resources and pass through config
        app_resources = get_app_resources(request)
        
        # Extract langfuse_handler for callbacks, keep others in configurable
        langfuse_handler = app_resources.pop("langfuse_handler", None)
        config = {
            "configurable": {
                "thread_id": thread_id,
                **app_resources
            }
        }
        
        # Add callbacks if langfuse_handler is available
        if langfuse_handler:
            config["callbacks"] = [langfuse_handler]

        # Check if streaming is enabled for first turn
        if metadata.stream:
            async def event_generator():
                yield f": thread_id {thread_id}\n\n"
                async with consolidated_stream(graph, state, config) as events:
                    async for chunk in events:
                        yield chunk

            return StreamingResponse(
                event_generator(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        result = await graph.ainvoke(state, config=config)
        return non_streaming_presenter(result, thread_id)


    # ---- Handle follow-up (requires audio) ----
    if metadata.thread_id and not has_audio:
        raise HTTPException(
            status_code=422,
            detail="Audio file is required for subsequent voice requests (when thread_id is provided)",
        )

    # Validate audio
    raw = await audio_file.read()
    await audio_file.close()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded audio_file is empty")
    if len(raw) > _MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio file too large")

    # Transcribe
    lang_code = None
    if metadata.foreign_language:
        try:
            print(f"metadata.foreign_language: {metadata.foreign_language.lower().capitalize()}")
            lang_code = get_language_code(metadata.foreign_language.lower().capitalize())
        except Exception:
            lang_code = None
    print(f"lang_code: {lang_code}")
    
    # Get openai session for transcription
    openai_session = request.app.state.openai_session
    transcript = (await transcribe_audio(
        openai_session, 
        raw, 
        lang_code=lang_code,
        content_type=audio_file.content_type
    )).strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="Could not transcribe any speech from the audio")

    # Build state with transcript
    state = _build_state_from_fields(
        message=transcript,
        student_level=metadata.student_level,
        foreign_language=metadata.foreign_language,
        native_language=metadata.native_language,
        tutor_gender=metadata.tutor_gender,
        student_gender=metadata.student_gender,
    )
    
    # Get app resources and pass through config
    app_resources = get_app_resources(request)
    
    # Extract langfuse_handler for callbacks, keep others in configurable
    langfuse_handler = app_resources.pop("langfuse_handler", None)
    config = {
        "configurable": {
            "thread_id": thread_id,
            **app_resources
        }
    }
    
    # Add callbacks if langfuse_handler is available
    if langfuse_handler:
        config["callbacks"] = [langfuse_handler]

    # ---- Stream or return full result ----
    if metadata.stream:
        async def event_generator():
            yield f": thread_id {thread_id}\n\n"
            yield f"event: transcript\ndata: {json.dumps({'text': transcript}, ensure_ascii=False)}\n\n"
            async with consolidated_stream(graph, state, config) as events:
                async for chunk in events:
                    yield chunk

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    result = await graph.ainvoke(state, config=config)
    return non_streaming_presenter(result, thread_id)


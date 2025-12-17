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
import asyncio

from app.interfaces import consolidated_stream, non_streaming_presenter
from app.services.audio.openai_audio import transcribe_audio
from app.routes.config import _MAX_AUDIO_BYTES
from app.services.language_validation import get_language_code
from app.services.logging_config import get_logger

router = APIRouter()
logger = get_logger(__name__)

# ---------- Models ----------

class ChatInput(BaseModel):
    thread_id: Optional[str] = Field(None, description="Stable thread/session identifier")
    message: Optional[str] = Field(None, description="User message; omit on first turn to initialize")
    stream: bool = Field(False, description="Whether to stream the response")

    # Initialization params used by initialize_state in your graph
    foreign_language: Optional[str] = Field(None, description="Foreign language full name, e.g. 'Russian' (optional, auto-detected for STT)")
    native_language: Optional[str] = None
    student_level: Optional[str] = None

    # Optional extras
    tutor_gender: Optional[str] = Field(None, pattern="^(male|female)$")
    student_gender: Optional[str] = Field(None, pattern="^(male|female)$")
    user_instructions: Optional[str] = Field(None, description="Custom instructions from the user to customize tutor behavior")
    
    # Chat mode: practice (default) or ask
    mode: Optional[str] = Field("practice", pattern="^(practice|ask)$", description="Chat mode: 'practice' for language practice, 'ask' for meta questions")
    ask_block_id: Optional[str] = Field(None, description="Block ID for grouping ask mode messages")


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
      1) First turn (no thread_id + no message): requires student_level, native_language (foreign_language optional)
      2) Subsequent turns (with thread_id): requires a non-empty message
    """
    has_message = body.message is not None and body.message.strip() != ""

    # Case 1: first turn init
    if not body.thread_id and not has_message:
        missing = [
            name for name, val in [
                ("student_level", body.student_level),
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
    foreign_language: Optional[str] = None,
    message: Optional[str] = None,
    student_level: Optional[str] = None,
    native_language: Optional[str] = None,
    tutor_gender: Optional[str] = None,
    student_gender: Optional[str] = None,
    user_instructions: Optional[str] = None,
    mode: Optional[str] = None,
    ask_block_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Single canonical state builder for chat routes.
    Builds the state dictionary from input fields for graph execution.
    """
    state: Dict[str, Any] = {}
    
    # Determine the mode (default to practice)
    current_mode = mode if mode in ("practice", "ask") else "practice"
    
    if message is not None and message.strip() != "":
        # Include mode and ask_block_id in message additional_kwargs
        msg_kwargs: Dict[str, Any] = {"mode": current_mode}
        if current_mode == "ask" and ask_block_id:
            msg_kwargs["ask_block_id"] = ask_block_id
        state["messages"] = [{
            "role": "user",
            "content": message,
            "additional_kwargs": msg_kwargs
        }]
    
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
    if user_instructions is not None:
        state["user_instructions"] = user_instructions
    
    # Set mode tracking in state
    state["current_mode"] = current_mode
    if current_mode == "ask" and ask_block_id:
        state["current_ask_block_id"] = ask_block_id
    
    return state

# ---------- Routes ----------

@router.post("/transcribe", status_code=status.HTTP_200_OK)
async def transcribe(
    request: Request,
    audio_file: UploadFile = File(..., description="Audio file (webm/mp3/wav) to transcribe"),
    foreign_language: Optional[str] = Form(None, description="Foreign language full name, e.g. 'Russian' (optional, auto-detected if not provided)"),
):
    """
    Transcribe audio to text endpoint:
    
    Accepts an audio file and returns the transcribed text.
    The foreign_language parameter is optional - if not provided, language will be auto-detected.
    
    Returns JSON with the transcribed text and detected language code.
    """
    logger.info(
        "Transcription request received",
        extra={
            "foreign_language": foreign_language or "auto-detect",
            "content_type": audio_file.content_type,
        }
    )
    
    # Validate audio
    raw = await audio_file.read()
    await audio_file.close()
    if not raw:
        logger.warning("Transcription request with empty audio file")
        raise HTTPException(status_code=400, detail="Uploaded audio_file is empty")
    if len(raw) > _MAX_AUDIO_BYTES:
        logger.warning(
            "Transcription request with file too large",
            extra={"file_size": len(raw), "max_size": _MAX_AUDIO_BYTES}
        )
        raise HTTPException(status_code=413, detail="Audio file too large")
    
    # Get language code for transcription (None enables auto-detection)
    lang_code = None
    if foreign_language:
        try:
            lang_code = get_language_code(foreign_language.lower().capitalize())
        except Exception as e:
            logger.warning(
                "Failed to get language code for transcription, will auto-detect",
                extra={"foreign_language": foreign_language, "error": str(e)}
            )
            lang_code = None
    
    # Get openai session for transcription
    openai_session = request.app.state.openai_session
    try:
        transcript = (await transcribe_audio(
            openai_session,
            raw,
            lang_code=lang_code,
            content_type=audio_file.content_type
        )).strip()
        
        if not transcript:
            logger.warning("Transcription returned empty result")
            raise HTTPException(status_code=400, detail="Could not transcribe any speech from the audio")
        
        logger.info(
            "Transcription completed successfully",
            extra={
                "foreign_language": foreign_language or "auto-detect",
                "language_code": lang_code,
                "transcript_length": len(transcript),
            }
        )
        
        return {
            "text": transcript,
            "language_code": lang_code
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "Transcription failed",
            extra={"foreign_language": foreign_language or "auto-detect", "error": str(e)},
            exc_info=True
        )
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(e)}"
        )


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
        user_instructions=body.user_instructions,
        mode=body.mode,
        ask_block_id=body.ask_block_id,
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
        logger.info(
            "Processing streaming chat request",
            extra={
                "thread_id": thread_id,
                "foreign_language": body.foreign_language,
                "native_language": body.native_language,
                "student_level": body.student_level,
                "has_message": bool(body.message),
                "mode": body.mode,
                "ask_block_id": body.ask_block_id,
            }
        )
        async def event_generator() -> AsyncGenerator[str, None]:
            yield f": thread_id {thread_id}\n\n"

            # Keepalive pings can help some mobile/proxy paths stay smooth
            async def keepalive():
                try:
                    while True:
                        await asyncio.sleep(15)
                        yield ": ping\n\n"
                except asyncio.CancelledError:
                    return

            keepalive_task: Optional[asyncio.Task] = None
            keepalive_queue: asyncio.Queue[str] = asyncio.Queue()

            async def keepalive_pump():
                async for item in keepalive():
                    await keepalive_queue.put(item)

            try:
                keepalive_task = asyncio.create_task(keepalive_pump())

                async with consolidated_stream(graph, state, config) as events:
                    while True:
                        # race consolidated events vs keepalive
                        get_event = asyncio.create_task(events.__anext__())
                        get_ping = asyncio.create_task(keepalive_queue.get())

                        done, pending = await asyncio.wait(
                            {get_event, get_ping},
                            return_when=asyncio.FIRST_COMPLETED,
                        )

                        for t in pending:
                            t.cancel()

                        for t in done:
                            if t is get_ping:
                                yield t.result()
                            else:
                                try:
                                    yield t.result()
                                except StopAsyncIteration:
                                    return

                logger.info("Streaming chat request completed successfully", extra={"thread_id": thread_id})

            except Exception as e:
                logger.error(
                    "Streaming chat request failed",
                    extra={"thread_id": thread_id, "error_type": type(e).__name__, "error_message": str(e)},
                    exc_info=True
                )
                raise
            finally:
                if keepalive_task:
                    keepalive_task.cancel()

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
        logger.info(
            "Processing non-streaming chat request",
            extra={
                "thread_id": thread_id,
                "foreign_language": body.foreign_language,
                "native_language": body.native_language,
                "student_level": body.student_level,
                "has_message": bool(body.message),
                "mode": body.mode,
                "ask_block_id": body.ask_block_id,
            }
        )
        result = await graph.ainvoke(state, config=config)
        logger.info(
            "Chat request completed successfully",
            extra={"thread_id": thread_id}
        )
        return non_streaming_presenter(result, thread_id)
    except Exception as e:
        logger.error(
            "Graph invoke error",
            extra={
                "thread_id": thread_id,
                "error_type": type(e).__name__,
                "error_message": str(e),
            },
            exc_info=True
        )
        error_detail = f"Graph invoke failed: {type(e).__name__}: {str(e) or 'Unknown error'}"
        raise HTTPException(status_code=500, detail=error_detail) from e


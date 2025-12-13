# app/features/chat/audio_nodes.py
from __future__ import annotations

from typing import Dict, Any, Optional
from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, BaseMessage

from app.features.chat.state import ChatState
from app.services.audio import generate_audio
from app.services.logging_config import get_logger


async def generate_ai_audio(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate audio for the most recent AI message (from call_model or call_model_ask).
    Expects:
      - pending_ai_audio_text
      - pending_ai_audio_voice
      - pending_ai_audio_instructions
    Attaches audio_url to the last AIMessage in state["messages"].
    Clears pending fields afterwards.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")

    text = (state.get("pending_ai_audio_text") or "").strip()
    voice = (state.get("pending_ai_audio_voice") or "").strip()
    instructions = state.get("pending_ai_audio_instructions")
    current_mode = state.get("current_mode", "practice")

    # Validate sessions are available
    if not openai_session:
        logger.error(
            "Missing openai_session for AI audio generation",
            extra={"thread_id": thread_id, "mode": current_mode},
        )
        return {
            "ai_audio_url": None,
            "pending_ai_audio_text": "",
            "pending_ai_audio_voice": "",
            "pending_ai_audio_instructions": None,
        }

    if not supabase_session:
        logger.error(
            "Missing supabase_session for AI audio generation",
            extra={"thread_id": thread_id, "mode": current_mode},
        )
        return {
            "ai_audio_url": None,
            "pending_ai_audio_text": "",
            "pending_ai_audio_voice": "",
            "pending_ai_audio_instructions": None,
        }

    if not text or not voice:
        logger.warning(
            "Skipping AI audio (missing pending text/voice)",
            extra={"thread_id": thread_id, "has_text": bool(text), "has_voice": bool(voice), "mode": current_mode},
        )
        return {
            "ai_audio_url": None,
            "pending_ai_audio_text": "",
            "pending_ai_audio_voice": "",
            "pending_ai_audio_instructions": None,
        }

    logger.info(
        "Generating AI audio",
        extra={"thread_id": thread_id, "mode": current_mode, "voice": voice, "text_length": len(text)},
    )

    try:
        audio_result = await generate_audio(
            openai_session=openai_session,
            supabase_session=supabase_session,
            text=text,
            voice=voice,
            filename_prefix="chat",
            thread_id=thread_id,
            storage="supabase",
            instructions=instructions,
        )
        audio_url = audio_result.get("url")
        logger.info(
            "AI audio generated successfully",
            extra={"thread_id": thread_id, "mode": current_mode, "has_url": bool(audio_url)},
        )
    except Exception as e:
        logger.exception(
            "Failed to generate AI audio",
            extra={"thread_id": thread_id, "mode": current_mode, "error": str(e)},
        )
        return {
            "ai_audio_url": None,
            "pending_ai_audio_text": "",
            "pending_ai_audio_voice": "",
            "pending_ai_audio_instructions": None,
        }

    # Attach to the *last* AIMessage (best effort)
    try:
        for m in reversed(state["messages"]):
            if isinstance(m, AIMessage):
                m.additional_kwargs = dict(m.additional_kwargs or {})
                m.additional_kwargs["audio_url"] = audio_url
                logger.info("AI audio attached to last AI message", extra={"thread_id": thread_id})
                break
        else:
            logger.warning("No AIMessage found to attach AI audio", extra={"thread_id": thread_id})
    except Exception:
        logger.exception("Failed attaching AI audio", extra={"thread_id": thread_id})

    # Clear pending fields so we never reuse stale values
    return {
        "ai_audio_url": audio_url,
        "pending_ai_audio_text": "",
        "pending_ai_audio_voice": "",
        "pending_ai_audio_instructions": None,
    }


async def generate_correction_audio(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate audio for the correction lane (from correct_response).
    ALWAYS generates audio (corrected or not) using pending_correction_audio_text.
    Then updates that message's correction record by setting ONLY audio_url.

    IMPORTANT: Do NOT overwrite `corrected` — it must remain whatever correct_response produced.
    Clears pending fields afterwards.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")

    message_id = (state.get("pending_correction_message_id") or "").strip()
    text = (state.get("pending_correction_audio_text") or "").strip()
    voice = (state.get("pending_correction_audio_voice") or "").strip()
    instructions = state.get("pending_correction_audio_instructions")

    # Fallbacks (defensive): if something went wrong upstream, still try to speak last user msg
    if not text:
        try:
            last: BaseMessage = state["messages"][-1]
            text = str(getattr(last, "content", "") or "").strip()
        except Exception:
            text = ""

    if not voice:
        # Voice is required for OpenAI TTS. If missing, fail safe with a default.
        voice = "shimmer"

    if not message_id:
        logger.warning(
            "Skipping correction audio (missing pending_correction_message_id)",
            extra={"thread_id": thread_id},
        )
        return {
            "pending_correction_message_id": "",
            "pending_correction_audio_text": "",
            "pending_correction_audio_voice": "",
            "pending_correction_audio_instructions": None,
        }

    if not text:
        logger.warning(
            "Skipping correction audio (no text to speak)",
            extra={"thread_id": thread_id, "message_id": message_id},
        )
        return {
            "pending_correction_message_id": "",
            "pending_correction_audio_text": "",
            "pending_correction_audio_voice": "",
            "pending_correction_audio_instructions": None,
        }

    # Read the existing correction record (created by correct_response)
    existing_record = (state.get("corrections") or {}).get(message_id) or {}
    existing_corrected = bool(existing_record.get("corrected", False))

    logger.info(
        "Generating correction audio",
        extra={"thread_id": thread_id, "message_id": message_id, "corrected": existing_corrected},
    )

    audio_result = await generate_audio(
        openai_session=openai_session,
        supabase_session=supabase_session,
        text=text,
        voice=voice,
        filename_prefix="chat",
        thread_id=thread_id,
        storage="supabase",
        instructions=instructions,
    )

    audio_url = audio_result.get("url")

    # Update ONLY audio_url; do NOT touch corrected / corrected_message / translation
    updated_record = dict(existing_record)
    updated_record["audio_url"] = audio_url

    logger.info(
        "Correction audio generated",
        extra={"thread_id": thread_id, "message_id": message_id, "corrected": existing_corrected},
    )

    # Clear pending fields + push correction update
    return {
        "corrections": {message_id: updated_record},
        "pending_correction_message_id": "",
        "pending_correction_audio_text": "",
        "pending_correction_audio_voice": "",
        "pending_correction_audio_instructions": None,
    }

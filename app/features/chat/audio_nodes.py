"""
Audio-related LangGraph nodes (race-free).

- generate_ai_audio_for_last_ai_message:
    consumes pending_ai_audio_* and attaches audio_url to the most recent AIMessage.

- generate_audio_for_pending_correction:
    consumes pending_correction_* and writes audio_url into corrections[message_id].audio_url.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from app.features.chat.state import ChatState
from app.services.audio import generate_audio
from app.services.logging_config import get_logger


def _clear_ai_pending() -> Dict[str, Any]:
    return {
        "pending_ai_audio_text": "",
        "pending_ai_audio_voice": "",
        "pending_ai_audio_instructions": None,
    }


def _clear_correction_pending() -> Dict[str, Any]:
    return {
        "pending_correction_message_id": "",
        "pending_correction_audio_text": "",
        "pending_correction_audio_voice": "",
        "pending_correction_audio_instructions": None,
    }


async def generate_ai_audio(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate audio for the most recent AI message and attach audio_url.

    Uses:
      - pending_ai_audio_text
      - pending_ai_audio_voice
      - pending_ai_audio_instructions
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    text: str = (state.get("pending_ai_audio_text") or "").strip()
    voice: str = (state.get("pending_ai_audio_voice") or "alloy").strip()
    instructions: Optional[str] = state.get("pending_ai_audio_instructions")

    if not text:
        logger.debug("AI audio node no-op (no pending_ai_audio_text)", extra={"thread_id": thread_id})
        return _clear_ai_pending()

    msgs = state.get("messages") or []
    if not msgs:
        logger.warning("AI audio node skipped (no messages)", extra={"thread_id": thread_id})
        return _clear_ai_pending()

    last_msg = msgs[-1]
    if not isinstance(last_msg, AIMessage):
        logger.warning(
            "AI audio node skipped (last message is not AIMessage)",
            extra={"thread_id": thread_id, "last_type": type(last_msg).__name__},
        )
        return _clear_ai_pending()

    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")

    logger.info(
        "Generating AI audio",
        extra={"thread_id": thread_id, "chars": len(text), "voice": voice},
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

    last_msg.additional_kwargs = dict(last_msg.additional_kwargs or {})
    last_msg.additional_kwargs["audio_url"] = audio_result.get("url")

    logger.info(
        "AI audio attached to last AI message",
        extra={"thread_id": thread_id, "has_url": bool(audio_result.get("url"))},
    )

    return {
        "messages": [last_msg],
        **_clear_ai_pending(),
    }


async def generate_correction_audio(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate audio for a pending correction and write into corrections[message_id].audio_url.

    Uses:
      - pending_correction_message_id
      - pending_correction_audio_text
      - pending_correction_audio_voice
      - pending_correction_audio_instructions
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    message_id: str = (state.get("pending_correction_message_id") or "").strip()
    text: str = (state.get("pending_correction_audio_text") or "").strip()
    voice: str = (state.get("pending_correction_audio_voice") or "alloy").strip()
    instructions: Optional[str] = state.get("pending_correction_audio_instructions")

    if not message_id or not text:
        logger.debug(
            "Correction audio node no-op (missing message_id or text)",
            extra={"thread_id": thread_id, "has_message_id": bool(message_id), "has_text": bool(text)},
        )
        return _clear_correction_pending()

    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")

    logger.info(
        "Generating correction audio",
        extra={"thread_id": thread_id, "chars": len(text), "voice": voice, "message_id": message_id},
    )

    audio_result = await generate_audio(
        openai_session=openai_session,
        supabase_session=supabase_session,
        text=text,
        voice=voice,
        filename_prefix="correction",
        thread_id=thread_id,
        storage="supabase",
        instructions=instructions,
    )

    url = audio_result.get("url")
    logger.info(
        "Correction audio generated",
        extra={"thread_id": thread_id, "message_id": message_id, "has_url": bool(url)},
    )

    # merge_dicts reducer will merge this into corrections dict
    return {
        "corrections": {message_id: {"audio_url": url}},
        **_clear_correction_pending(),
    }

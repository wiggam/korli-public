"""Graph nodes for chat feature"""

from typing import Dict, Any, List, Optional
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, BaseMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from app.services.llm import llm_response, llm_summary, llm_response_correction, llm_translation
from app.features.chat.state import ChatState, CorrectionRecord
from app.features.chat.config import (
    MESSAGES_BEFORE_SUMMARY,
    MESSAGES_TO_KEEP,
    PRACTICE_MESSAGES_BEFORE_SUMMARY,
    PRACTICE_MESSAGES_TO_KEEP,
    ASK_MESSAGES_BEFORE_SUMMARY,
    ASK_MESSAGES_TO_KEEP,
    GENDER_TO_VOICE,
    AI_AUDIO_INSTRUCTIONS,
    USER_CORRECTION_AUDIO_INSTRUCTIONS,
    ASK_MODE_AUDIO_INSTRUCTIONS,
)
from app.features.prompts.chat.prompt_utils import ChatPromptHelper
from app.features.chat.models import LLMSummary, LLMResponseCorrection, LLMTranslation
from app.services.language_validation import get_language_greeting, get_language_topic, get_greeting_audio_url
from app.services.concurrency import openai_limits
from app.services.logging_config import get_logger


def generate_static_greeting(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate the opening greeting for the conversation using static pre-defined greetings.
    Uses pre-generated audio URL. Used when no user instructions are provided.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    logger.info(
        "Generating static greeting",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
        },
    )

    native_language_greeting: str = get_language_greeting(state["native_language"])
    foreign_language_greeting: str = get_language_greeting(state["foreign_language"])

    if state.get("student_level") not in ["A1", "A2"]:
        native_language_greeting = f"{native_language_greeting} {get_language_topic(state['native_language'])}"
        foreign_language_greeting = f"{foreign_language_greeting} {get_language_topic(state['foreign_language'])}"

    tutor_gender = state.get("tutor_gender", "female")
    audio_url = get_greeting_audio_url(
        language=state["foreign_language"],
        student_level=state["student_level"],
        gender=tutor_gender,
    )

    ai_message = AIMessage(
        content=foreign_language_greeting,
        additional_kwargs={"translation": native_language_greeting, "audio_url": audio_url},
    )

    logger.info("Static greeting generated successfully", extra={"thread_id": thread_id})

    return {"messages": [ai_message]}


async def generate_llm_greeting(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate an LLM-based greeting when user instructions are provided.
    Sets up pending audio fields for dynamic audio generation.
    
    Uses streaming-friendly approach:
    1. First call: Get raw foreign language response (no structured output)
    2. Second call: Get translation using structured output
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    logger.info(
        "Generating LLM greeting with user instructions",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
            "has_instructions": bool(state.get("user_instructions")),
        },
    )

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
        user_instructions=state.get("user_instructions"),
    )

    # First call: Get raw foreign language response (streaming-friendly)
    system_prompt = prompt_helper.create_initial_greeting_prompt()
    messages = [SystemMessage(content=system_prompt)]

    llm = llm_response()
    async with openai_limits():
        response = await llm.ainvoke(messages)
    
    foreign_language_message = response.content

    # Second call: Get translation using structured output
    translation_prompt = prompt_helper.create_translation_prompt(foreign_language_message)
    translation_messages = [SystemMessage(content=translation_prompt)]
    
    translation_llm = llm_translation().with_structured_output(LLMTranslation)
    async with openai_limits():
        translation_response: LLMTranslation = await translation_llm.ainvoke(translation_messages)

    ai_message = AIMessage(
        content=foreign_language_message,
        additional_kwargs={"translation": translation_response.translation},
    )

    voice = GENDER_TO_VOICE.get(state.get("tutor_gender", "male"), "ash")

    logger.info("LLM greeting generated successfully", extra={"thread_id": thread_id})

    return {
        "messages": [ai_message],
        "pending_ai_audio_text": foreign_language_message,
        "pending_ai_audio_voice": voice,
        "pending_ai_audio_instructions": AI_AUDIO_INSTRUCTIONS,
    }


def _filter_practice_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """
    Filter messages to only include practice mode messages.
    Messages without a mode are assumed to be practice messages (backwards compatibility).
    """
    practice_messages = []
    for msg in messages:
        msg_mode = getattr(msg, "additional_kwargs", {}).get("mode", "practice")
        if msg_mode != "ask":
            practice_messages.append(msg)
    return practice_messages


def _strip_metadata_for_llm(messages: List[BaseMessage]) -> List[BaseMessage]:
    """
    Create clean copies of messages for LLM invocation.
    Strips additional_kwargs (mode, translation, audio_url, ask_block_id) 
    to reduce token usage and prevent confusion.
    
    Only the message content and role are preserved.
    """
    clean_messages = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            clean_messages.append(AIMessage(content=msg.content))
        elif isinstance(msg, HumanMessage):
            clean_messages.append(HumanMessage(content=msg.content))
        elif isinstance(msg, SystemMessage):
            clean_messages.append(SystemMessage(content=msg.content))
        else:
            # For other message types, just append as-is
            clean_messages.append(msg)
    return clean_messages


async def call_model(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate a response from the LLM during ongoing conversation.

    Audio generation is split into its own node.
    This node sets pending_ai_audio_* fields.
    
    Uses streaming-friendly approach:
    1. First call: Get raw foreign language response (no structured output)
    2. Second call: Get translation using structured output
    
    Note: Only practice mode messages are sent to the LLM to keep the
    conversation focused. Ask mode messages are filtered out.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    # Filter to only practice messages for cleaner context
    practice_messages = _filter_practice_messages(state["messages"])

    logger.info(
        "Calling LLM model for response",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
            "total_message_count": len(state["messages"]),
            "practice_message_count": len(practice_messages),
            "has_summary": bool(state.get("summary") or state.get("practice_summary")),
        },
    )

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
        user_instructions=state.get("user_instructions"),
    )
    
    # Use practice_summary if available, fall back to legacy summary
    summary: str = state.get("practice_summary") or state.get("summary", "")

    # Strip metadata from messages before sending to LLM (reduces tokens, prevents confusion)
    clean_practice_messages = _strip_metadata_for_llm(practice_messages)
    
    if summary:
        summary_message: str = prompt_helper.create_summary_message(summary, len(practice_messages))
        messages: List[BaseMessage] = [
            SystemMessage(content=prompt_helper.system_prompt),
            HumanMessage(content=summary_message),
        ] + clean_practice_messages
    else:
        messages: List[BaseMessage] = [SystemMessage(content=prompt_helper.system_prompt)] + clean_practice_messages

    # First call: Get raw foreign language response (streaming-friendly)
    llm = llm_response()
    async with openai_limits():
        response = await llm.ainvoke(messages)
    
    foreign_language_message = response.content

    # Second call: Get translation using structured output
    translation_prompt = prompt_helper.create_translation_prompt(foreign_language_message)
    translation_messages = [SystemMessage(content=translation_prompt)]
    
    translation_llm = llm_translation().with_structured_output(LLMTranslation)
    async with openai_limits():
        translation_response: LLMTranslation = await translation_llm.ainvoke(translation_messages)

    ai_message = AIMessage(
        content=foreign_language_message,
        additional_kwargs={"translation": translation_response.translation},
    )

    voice = GENDER_TO_VOICE.get(state.get("tutor_gender", "male"), "ash")

    return {
        "messages": [ai_message],
        "pending_ai_audio_text": foreign_language_message,
        "pending_ai_audio_voice": voice,
        "pending_ai_audio_instructions": AI_AUDIO_INSTRUCTIONS,
    }


def should_summarize(state: ChatState) -> bool:
    """
    Determine if summarization is needed based on current mode.
    Only counts messages of the current mode type.
    """
    logger = get_logger(__name__)
    current_mode = get_current_mode(state)
    
    if current_mode == "ask":
        # Count only ask mode messages
        ask_count = sum(
            1 for m in state.get("messages", [])
            if getattr(m, "additional_kwargs", {}).get("mode") == "ask"
        )
        should = ask_count > ASK_MESSAGES_BEFORE_SUMMARY
        
        if should:
            logger.info(
                "Ask mode summarization triggered",
                extra={
                    "ask_message_count": ask_count,
                    "threshold": ASK_MESSAGES_BEFORE_SUMMARY,
                    "foreign_language": state.get("foreign_language"),
                },
            )
        return should
    else:
        # Count only practice mode messages (messages without mode or with mode="practice")
        practice_count = sum(
            1 for m in state.get("messages", [])
            if getattr(m, "additional_kwargs", {}).get("mode", "practice") != "ask"
        )
        should = practice_count > PRACTICE_MESSAGES_BEFORE_SUMMARY
        
        if should:
            logger.info(
                "Practice mode summarization triggered",
                extra={
                    "practice_message_count": practice_count,
                    "threshold": PRACTICE_MESSAGES_BEFORE_SUMMARY,
                    "foreign_language": state.get("foreign_language"),
                },
            )
        return should


async def summarize_conversation(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Summarize conversation messages based on current mode.
    Practice and Ask modes have separate summaries and thresholds.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")
    current_mode = get_current_mode(state)
    
    # Determine mode-specific settings
    if current_mode == "ask":
        messages_to_keep = ASK_MESSAGES_TO_KEEP
        summary_field = "ask_summary"
        existing_summary = state.get("ask_summary", "")
        # Filter to only ask mode messages
        mode_messages = [
            m for m in state.get("messages", [])
            if getattr(m, "additional_kwargs", {}).get("mode") == "ask"
        ]
    else:
        messages_to_keep = PRACTICE_MESSAGES_TO_KEEP
        summary_field = "practice_summary"
        existing_summary = state.get("practice_summary") or state.get("summary", "")
        # Filter to only practice mode messages
        mode_messages = [
            m for m in state.get("messages", [])
            if getattr(m, "additional_kwargs", {}).get("mode", "practice") != "ask"
        ]

    logger.info(
        "Starting conversation summarization",
        extra={
            "thread_id": thread_id,
            "mode": current_mode,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
            "total_messages": len(state["messages"]),
            "mode_messages": len(mode_messages),
            "messages_to_keep": messages_to_keep,
        },
    )
    
    # If not enough mode-specific messages, skip summarization
    if len(mode_messages) <= messages_to_keep:
        logger.info(
            "Skipping summarization - not enough mode-specific messages",
            extra={"thread_id": thread_id, "mode": current_mode, "mode_messages": len(mode_messages)},
        )
        return {}

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )

    # Calculate which messages to summarize (oldest mode-specific messages)
    messages_to_summarize_count = len(mode_messages) - messages_to_keep
    messages_to_summarize = mode_messages[:messages_to_summarize_count]

    human_summary_prompt, system_summary_prompt = prompt_helper.create_summary_prompts(
        summary_length=len(messages_to_summarize),
        messages_to_summarize=messages_to_summarize,
        existing_summary=existing_summary,
    )

    summary_messages: List[BaseMessage] = [
        SystemMessage(content=system_summary_prompt),
        HumanMessage(content=human_summary_prompt),
    ]

    structured_llm = llm_summary().with_structured_output(LLMSummary)
    async with openai_limits():
        response: LLMSummary = await structured_llm.ainvoke(summary_messages)

    # Delete the summarized messages from state
    delete_messages: List[RemoveMessage] = [RemoveMessage(id=m.id) for m in messages_to_summarize]

    logger.info(
        "Conversation summarization completed",
        extra={
            "thread_id": thread_id,
            "mode": current_mode,
            "summary_field": summary_field,
            "summary_length": len(response.summary),
            "messages_deleted": len(delete_messages),
        },
    )

    # Return mode-specific summary and also update legacy summary for backwards compatibility
    result = {
        summary_field: response.summary,
        "messages": delete_messages,
    }
    
    # Also update legacy summary field for practice mode (backwards compatibility)
    if current_mode == "practice":
        result["summary"] = response.summary
    
    return result


async def correct_response(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Correct the user's previous message for grammar and language errors.

    Audio generation is split into its own node.
    This node sets pending_correction_* fields and returns correction metadata.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")

    logger.info(
        "Starting response correction",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
        },
    )

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
        user_instructions=state.get("user_instructions"),
    )

    # Find the last HumanMessage (user's message to correct)
    # We need to search backwards since call_model may have already added an AI message
    message: Optional[BaseMessage] = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            message = msg
            break
    
    if message is None:
        logger.warning(
            "No user message found to correct",
            extra={"thread_id": thread_id, "message_count": len(state["messages"])},
        )
        return {
            "pending_correction_message_id": "",
            "pending_correction_audio_text": "",
            "pending_correction_audio_voice": "",
            "pending_correction_audio_instructions": None,
        }
    
    message_id = message.id
    
    logger.debug(
        "Correcting user message",
        extra={"thread_id": thread_id, "message_id": message_id, "content_preview": message.content[:50] if message.content else ""},
    )

    human_correction_prompt: str = prompt_helper.create_human_correction_prompt(message)

    messages: List[BaseMessage] = [
        SystemMessage(content=prompt_helper.system_correction_prompt),
        HumanMessage(content=human_correction_prompt),
    ]

    structured_llm = llm_response_correction().with_structured_output(LLMResponseCorrection)
    async with openai_limits():
        response: LLMResponseCorrection = await structured_llm.ainvoke(messages)

    logger.info(
        "Response correction completed",
        extra={"thread_id": thread_id, "corrected": response.corrected},
    )

    # Which text to speak
    text_for_audio = response.corrected_foreign_language if response.corrected else message.content

    correction_record: CorrectionRecord = {
        "corrected_message": response.corrected_foreign_language if response.corrected else "",
        "translation": response.native_language_message,
        "corrected": response.corrected,
        "audio_url": None,  # will be filled by generate_audio_for_pending_correction node
    }

    voice = GENDER_TO_VOICE.get(state.get("student_gender", "female"), "shimmer")

    return {
        "corrections": {message_id: correction_record},
        "pending_correction_message_id": message_id,
        "pending_correction_audio_text": text_for_audio,
        "pending_correction_audio_voice": voice,
        "pending_correction_audio_instructions": USER_CORRECTION_AUDIO_INSTRUCTIONS,
    }


# ============================================================================
# ASK MODE NODES
# ============================================================================

def _build_ask_mode_context(state: ChatState) -> str:
    """
    Build context string for ask mode including:
    - Practice conversation history
    - Practice summary if available
    - Corrections information
    """
    context_parts = []
    
    # Add practice summary if available
    practice_summary = state.get("practice_summary") or state.get("summary", "")
    if practice_summary:
        context_parts.append(f"## Conversation Summary\n{practice_summary}")
    
    # Add corrections context
    corrections = state.get("corrections", {})
    if corrections:
        correction_lines = []
        for msg_id, record in corrections.items():
            if record.get("corrected"):
                correction_lines.append(
                    f"- Original was corrected to: {record.get('corrected_message', '')} "
                    f"(Translation: {record.get('translation', '')})"
                )
        if correction_lines:
            context_parts.append("## Recent Corrections\n" + "\n".join(correction_lines[-5:]))  # Last 5 corrections
    
    # Add recent practice messages (filter by mode)
    practice_messages = []
    for msg in state.get("messages", []):
        msg_mode = getattr(msg, "additional_kwargs", {}).get("mode", "practice")
        if msg_mode == "practice":
            role = "Student" if isinstance(msg, HumanMessage) else "Tutor"
            content = msg.content if hasattr(msg, "content") else str(msg)
            practice_messages.append(f"{role}: {content}")
    
    if practice_messages:
        # Keep last 10 practice messages for context
        recent = practice_messages[-10:]
        context_parts.append("## Recent Practice Conversation\n" + "\n".join(recent))
    
    return "\n\n".join(context_parts)


def _build_ask_mode_system_prompt(state: ChatState) -> str:
    """Build the system prompt for ask mode."""
    foreign_language = state.get("foreign_language", "the target language")
    native_language = state.get("native_language", "their native language")
    student_level = state.get("student_level", "intermediate")
    
    return f"""You are a helpful language tutor assistant. The student is learning {foreign_language} at the {student_level} level.

Your role is to answer the student's questions about the conversation, language learning, grammar, vocabulary, or anything related to their learning journey.

Guidelines:
- Answer in whatever language best helps the student understand (usually {native_language}, but you may use {foreign_language} for examples)
- Be concise but thorough
- Use examples from the conversation when relevant
- If explaining grammar or vocabulary, provide clear explanations suitable for a {student_level} learner
- Be encouraging and supportive

You have access to the conversation context including recent messages and any corrections that were made."""


async def call_model_ask(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate a response for ask mode - answering meta questions about the conversation.
    
    Unlike practice mode:
    - Can respond in any language
    - Has access to full conversation context including corrections
    - No structured foreign/native language format
    - No translation needed (response can be in any language)
    
    Uses streaming-friendly approach with no structured output.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")
    
    logger.info(
        "Calling LLM model for ask mode response",
        extra={
            "thread_id": thread_id,
            "foreign_language": state.get("foreign_language"),
            "native_language": state.get("native_language"),
            "student_level": state.get("student_level"),
            "message_count": len(state.get("messages", [])),
            "mode": "ask",
        },
    )
    
    # Build context and system prompt
    context = _build_ask_mode_context(state)
    system_prompt = _build_ask_mode_system_prompt(state)
    
    # Get the user's question (last message)
    user_messages = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    if not user_messages:
        logger.warning("No user message found for ask mode", extra={"thread_id": thread_id})
        return {}
    
    user_question = user_messages[-1].content
    
    # Build the prompt with context
    human_prompt = f"""## Conversation Context
{context}

## Student's Question
{user_question}

Please answer the student's question helpfully."""

    messages: List[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_prompt),
    ]
    
    # Use raw LLM call (streaming-friendly, no structured output)
    llm = llm_response()
    async with openai_limits():
        response = await llm.ainvoke(messages)
    
    response_text = response.content
    
    # Get ask_block_id from state or from the user message
    ask_block_id = state.get("current_ask_block_id")
    if not ask_block_id and user_messages:
        ask_block_id = getattr(user_messages[-1], "additional_kwargs", {}).get("ask_block_id")
    
    # Create AI message with ask mode metadata
    ai_message = AIMessage(
        content=response_text,
        additional_kwargs={
            "mode": "ask",
            "ask_block_id": ask_block_id,
        },
    )
    
    # Use tutor voice for TTS
    voice = GENDER_TO_VOICE.get(state.get("tutor_gender", "female"), "shimmer")
    
    logger.info(
        "Ask mode response generated",
        extra={
            "thread_id": thread_id,
            "ask_block_id": ask_block_id,
            "response_length": len(response_text),
        },
    )
    
    return {
        "messages": [ai_message],
        "pending_ai_audio_text": response_text,
        "pending_ai_audio_voice": voice,
        "pending_ai_audio_instructions": ASK_MODE_AUDIO_INSTRUCTIONS,
    }


def skip_correction(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    No-op node for ask mode to skip correction processing.
    Clears any pending correction fields to prevent stale data.
    """
    return {
        "pending_correction_message_id": "",
        "pending_correction_audio_text": "",
        "pending_correction_audio_voice": "",
        "pending_correction_audio_instructions": None,
    }


def get_current_mode(state: ChatState) -> str:
    """
    Determine the current mode from state or from the last user message.
    """
    # Check state-level mode first
    mode = state.get("current_mode")
    if mode in ("practice", "ask"):
        return mode
    
    # Fall back to checking the last user message
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            msg_mode = getattr(msg, "additional_kwargs", {}).get("mode")
            if msg_mode in ("practice", "ask"):
                return msg_mode
            break
    
    return "practice"  # Default


def should_summarize_practice(state: ChatState) -> bool:
    """Check if practice mode messages need summarization."""
    logger = get_logger(__name__)
    
    # Count only practice mode messages
    practice_count = sum(
        1 for m in state.get("messages", [])
        if getattr(m, "additional_kwargs", {}).get("mode", "practice") == "practice"
    )
    
    should = practice_count > PRACTICE_MESSAGES_BEFORE_SUMMARY
    
    if should:
        logger.info(
            "Practice summarization triggered",
            extra={
                "practice_count": practice_count,
                "threshold": PRACTICE_MESSAGES_BEFORE_SUMMARY,
            },
        )
    return should


def should_summarize_ask(state: ChatState) -> bool:
    """Check if ask mode messages need summarization."""
    logger = get_logger(__name__)
    
    # Count only ask mode messages
    ask_count = sum(
        1 for m in state.get("messages", [])
        if getattr(m, "additional_kwargs", {}).get("mode") == "ask"
    )
    
    should = ask_count > ASK_MESSAGES_BEFORE_SUMMARY
    
    if should:
        logger.info(
            "Ask summarization triggered",
            extra={
                "ask_count": ask_count,
                "threshold": ASK_MESSAGES_BEFORE_SUMMARY,
            },
        )
    return should

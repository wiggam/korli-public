"""Graph nodes for chat feature"""

from typing import Dict, Any, List, Optional
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, BaseMessage, AIMessage
from langchain_core.runnables import RunnableConfig
from app.services.llm import llm_response, llm_summary, llm_response_correction
from app.features.chat.state import ChatState, CorrectionRecord
from app.features.chat.config import MESSAGES_BEFORE_SUMMARY, MESSAGES_TO_KEEP, GENDER_TO_VOICE, AI_AUDIO_INSTRUCTIONS, USER_CORRECTION_AUDIO_INSTRUCTIONS
from app.features.prompts.chat.prompt_utils import ChatPromptHelper
from app.features.chat.models import LLMTurn, LLMSummary, LLMResponseCorrection
from app.services.language_validation import get_language_greeting, get_language_topic, get_greeting_audio_url
from app.services.audio import generate_audio
from app.services.concurrency import openai_limits
from app.services.logging_config import get_logger

def generate_initial_question(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate the opening greeting for the conversation.
    
    Uses pre-defined A1-level greetings from the language map.
    The greeting is simple ("Hello! How are you?") and shown in both
    the student's target (foreign) and native languages.
    Includes pre-generated audio URL based on student level and tutor gender.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")
    
    logger.info(
        "Generating initial question",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
        }
    )
    
    # Get langfuse client from config (passed through from app.state)
    langfuse_client = config.get("configurable", {}).get("langfuse_client")
    
    # Recreate prompt_helper from persisted state fields
    # Note: For initial question, we don't actually use prompts, so langfuse_client can be None
    # But we keep the signature consistent with other nodes
    # prompt_helper = ChatPromptHelper(
    #     student_level=state["student_level"],
    #     foreign_language=state["foreign_language"],
    #     native_language=state["native_language"],
    #     langfuse_client=langfuse_client,
    # )
    
    # Build messages specifically for initial question generation
    native_language_greeting: str = get_language_greeting(state["native_language"])
    foreign_language_greeting: str = get_language_greeting(state["foreign_language"])
    if state.get("student_level") not in ["A1", "A2"]:
        native_language_greeting = f"{native_language_greeting} {get_language_topic(state['native_language'])}"
        foreign_language_greeting = f"{foreign_language_greeting} {get_language_topic(state['foreign_language'])}"

    # Get pre-generated audio URL for the greeting
    tutor_gender = state.get("tutor_gender", "female")
    audio_url = get_greeting_audio_url(
        language=state["foreign_language"],
        student_level=state["student_level"],
        gender=tutor_gender
    )

    ai_message = AIMessage(
        content=foreign_language_greeting,
        additional_kwargs={
            "translation": native_language_greeting,
            "audio_url": audio_url
        }
    )
    
    logger.info(
        "Initial question generated successfully",
        extra={"thread_id": thread_id}
    )
    
    return {"messages": [ai_message]}

async def call_model(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate a response from the LLM during ongoing conversation.
    
    Stores foreign language in message content, translation in metadata.
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")
    
    logger.info(
        "Calling LLM model for response",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
            "message_count": len(state["messages"]),
            "has_summary": bool(state.get("summary")),
        }
    )
    
    # Get resources from config (passed through from app.state)
    langfuse_client = config.get("configurable", {}).get("langfuse_client")
    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")
    
    # Recreate prompt_helper from persisted state fields
    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )
    summary: str = state.get("summary", "")

    # Build messages with proper system prompt
    if summary:
        # Create summary message using the prompt helper
        summary_message: str = prompt_helper.create_summary_message(summary, len(state["messages"]))
        messages: List[BaseMessage] = [
            SystemMessage(content=prompt_helper.system_prompt),
            HumanMessage(content=summary_message)
        ] + state["messages"]
    else:
        # Regular conversation flow (no summary yet)
        messages: List[BaseMessage] = [
            SystemMessage(content=prompt_helper.system_prompt)
        ] + state["messages"]
    
    # Get structured response with both foreign and native language messages
    structured_llm = llm_response().with_structured_output(LLMTurn)
    async with openai_limits():
        response: LLMTurn = await structured_llm.ainvoke(messages)

    logger.debug(
        "LLM response received, generating audio",
        extra={"thread_id": thread_id}
    )

    # Get thread_id from config for organizing audio files
    thread_id = config.get("configurable", {}).get("thread_id")

    # Generate audio for the response and upload to Supabase
    audio_result = await generate_audio(
        openai_session=openai_session,
        supabase_session=supabase_session,
        text=response.foreign_language_message,
        voice=GENDER_TO_VOICE.get(state.get("tutor_gender", "male"), "ash"),
        filename_prefix="chat",
        thread_id=thread_id,
        storage="supabase",
        instructions=AI_AUDIO_INSTRUCTIONS
    )
    
    # Store foreign language message with translation and audio URL in metadata
    ai_message = AIMessage(
        content=response.foreign_language_message,
        additional_kwargs={
            "translation": response.native_language_message,
            "audio_url": audio_result["url"]
        }
    )
    
    logger.info(
        "Model response generated successfully",
        extra={"thread_id": thread_id}
    )
    
    return {"messages": [ai_message]}

def should_summarize(state: ChatState) -> bool:
    """
    Check if conversation history needs summarization.
    
    Returns:
        True if message count exceeds threshold, False otherwise
    """
    logger = get_logger(__name__)
    message_count = len(state["messages"])
    should = message_count > MESSAGES_BEFORE_SUMMARY
    
    if should:
        logger.info(
            "Summarization triggered",
            extra={
                "message_count": message_count,
                "threshold": MESSAGES_BEFORE_SUMMARY,
                "foreign_language": state.get("foreign_language"),
            }
        )
    
    return should

async def summarize_conversation(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Manage conversation history with rolling summaries.
    
    When the history exceeds threshold (configured in config.py):
    1. Keep the most recent messages (MESSAGES_TO_KEEP)
    2. Summarize the older messages in the foreign language
    3. Store summary separately, remove old messages
    """
    logger = get_logger(__name__)
    thread_id = config.get("configurable", {}).get("thread_id")
    
    logger.info(
        "Starting conversation summarization",
        extra={
            "thread_id": thread_id,
            "foreign_language": state["foreign_language"],
            "native_language": state["native_language"],
            "student_level": state["student_level"],
            "total_messages": len(state["messages"]),
            "messages_to_summarize": len(state["messages"]) - MESSAGES_TO_KEEP,
            "messages_to_keep": MESSAGES_TO_KEEP,
        }
    )
    
    # Get langfuse client from config
    langfuse_client = config.get("configurable", {}).get("langfuse_client")
    
    # Recreate prompt_helper from persisted state fields
    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )
    
    # Split messages: older ones to summarize vs recent ones to keep
    messages_to_summarize = state["messages"][:-MESSAGES_TO_KEEP]
    
    # Get existing summary (if any) to include in the new summary
    existing_summary: str = state.get("summary", "")
    
    # Create summary prompts
    human_summary_prompt: str
    system_summary_prompt: str
    human_summary_prompt, system_summary_prompt = prompt_helper.create_summary_prompts(
        summary_length=len(messages_to_summarize),
        messages_to_summarize=messages_to_summarize,
        existing_summary=existing_summary
    )
    
    # Build messages for summarization
    summary_messages: List[BaseMessage] = [
        SystemMessage(content=system_summary_prompt),
        HumanMessage(content=human_summary_prompt)
    ]
    
    # Get structured summary response
    structured_llm = llm_summary().with_structured_output(LLMSummary)
    async with openai_limits():
        response: LLMSummary = await structured_llm.ainvoke(summary_messages)
    
    # Delete the old messages that were summarized
    delete_messages: List[RemoveMessage] = [RemoveMessage(id=m.id) for m in messages_to_summarize]
    
    logger.info(
        "Conversation summarization completed",
        extra={
            "thread_id": thread_id,
            "summary_length": len(response.summary),
        }
    )
    
    return {
        "summary": response.summary,
        "messages": delete_messages
    }

async def correct_response(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Correct the user's previous message for grammar and language errors.
    
    Analyzes the last user message and provides corrections if needed.
    Stores correction information in the corrections dict keyed by message ID.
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
        }
    )
    
    # Get resources from config
    langfuse_client = config.get("configurable", {}).get("langfuse_client")
    openai_session = config.get("configurable", {}).get("openai_session")
    supabase_session = config.get("configurable", {}).get("supabase_session")
    
    # Recreate prompt_helper from persisted state fields
    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )
    message: BaseMessage = state["messages"][-1]

    # Create human correction prompt
    human_correction_prompt: str = prompt_helper.create_human_correction_prompt(message)

    # Build messages for response correction
    messages: List[BaseMessage] = [
        SystemMessage(content=prompt_helper.system_correction_prompt),
        HumanMessage(content=human_correction_prompt)
    ]

    # Get structured response correction
    structured_llm = llm_response_correction().with_structured_output(LLMResponseCorrection)
    async with openai_limits():
        response: LLMResponseCorrection = await structured_llm.ainvoke(messages)

    logger.info(
        "Response correction completed",
        extra={
            "thread_id": thread_id,
            "corrected": response.corrected,
        }
    )

    # Generate audio for either correction or original message
    audio_url = None
    if response.corrected:
        text_for_audio = response.corrected_foreign_language
    else:
        text_for_audio = message.content
    
    logger.debug(
        "Generating audio for correction",
        extra={
            "thread_id": thread_id,
            "corrected": response.corrected,
        }
    )
    
    # Generate audio
    audio_result = await generate_audio(
        openai_session=openai_session,
        supabase_session=supabase_session,
        text=text_for_audio,
        voice=GENDER_TO_VOICE.get(state.get("student_gender", "female"), "shimmer"),
        filename_prefix="chat",
        thread_id=thread_id,
        storage="supabase",
        instructions=USER_CORRECTION_AUDIO_INSTRUCTIONS
    )
    audio_url = audio_result["url"]
    
    correction_record: CorrectionRecord = {
        "corrected_message": response.corrected_foreign_language if response.corrected else "",
        "translation": response.native_language_message,
        "corrected": response.corrected,
        "audio_url": audio_url
    }

    logger.debug(
        "Correction record created",
        extra={
            "thread_id": thread_id,
            "message_id": message.id,
            "corrected": response.corrected,
        }
    )

    return {"corrections": {message.id: correction_record}}
    

"""Graph nodes for chat feature"""

from typing import Dict, Any, List, Optional
from langchain_core.messages import SystemMessage, HumanMessage, RemoveMessage, BaseMessage, AIMessage
from langchain_core.runnables import RunnableConfig

from app.services.llm import llm_response, llm_summary, llm_response_correction
from app.features.chat.state import ChatState, CorrectionRecord
from app.features.chat.config import (
    MESSAGES_BEFORE_SUMMARY,
    MESSAGES_TO_KEEP,
    GENDER_TO_VOICE,
    AI_AUDIO_INSTRUCTIONS,
    USER_CORRECTION_AUDIO_INSTRUCTIONS,
)
from app.features.prompts.chat.prompt_utils import ChatPromptHelper
from app.features.chat.models import LLMTurn, LLMSummary, LLMResponseCorrection
from app.services.language_validation import get_language_greeting, get_language_topic, get_greeting_audio_url
from app.services.concurrency import openai_limits
from app.services.logging_config import get_logger


def generate_initial_question(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate the opening greeting for the conversation.
    Uses pre-generated audio URL.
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

    logger.info("Initial question generated successfully", extra={"thread_id": thread_id})

    return {"messages": [ai_message]}


async def call_model(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
    """
    Generate a response from the LLM during ongoing conversation.

    Audio generation is split into its own node.
    This node sets pending_ai_audio_* fields.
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
        },
    )

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )
    summary: str = state.get("summary", "")

    if summary:
        summary_message: str = prompt_helper.create_summary_message(summary, len(state["messages"]))
        messages: List[BaseMessage] = [
            SystemMessage(content=prompt_helper.system_prompt),
            HumanMessage(content=summary_message),
        ] + state["messages"]
    else:
        messages: List[BaseMessage] = [SystemMessage(content=prompt_helper.system_prompt)] + state["messages"]

    structured_llm = llm_response().with_structured_output(LLMTurn)
    async with openai_limits():
        response: LLMTurn = await structured_llm.ainvoke(messages)

    ai_message = AIMessage(
        content=response.foreign_language_message,
        additional_kwargs={"translation": response.native_language_message},
    )

    voice = GENDER_TO_VOICE.get(state.get("tutor_gender", "male"), "ash")

    return {
        "messages": [ai_message],
        "pending_ai_audio_text": response.foreign_language_message,
        "pending_ai_audio_voice": voice,
        "pending_ai_audio_instructions": AI_AUDIO_INSTRUCTIONS,
    }


def should_summarize(state: ChatState) -> bool:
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
            },
        )
    return should


async def summarize_conversation(state: ChatState, config: RunnableConfig) -> Dict[str, Any]:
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
        },
    )

    langfuse_client = config.get("configurable", {}).get("langfuse_client")

    prompt_helper = ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )

    messages_to_summarize = state["messages"][:-MESSAGES_TO_KEEP]
    existing_summary: str = state.get("summary", "")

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

    delete_messages: List[RemoveMessage] = [RemoveMessage(id=m.id) for m in messages_to_summarize]

    logger.info(
        "Conversation summarization completed",
        extra={"thread_id": thread_id, "summary_length": len(response.summary)},
    )

    return {"summary": response.summary, "messages": delete_messages}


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
    )

    message: BaseMessage = state["messages"][-1]
    message_id = message.id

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

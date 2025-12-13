"""LangGraph workflow for chat conversations"""

from typing import Literal, Dict, Any
from langfuse import Langfuse
from langgraph.graph import StateGraph, END, START

from app.features.chat.state import ChatState
from app.features.prompts.chat.prompt_utils import ChatPromptHelper
from app.features.chat.nodes import (
    generate_initial_question,
    call_model,
    should_summarize,
    summarize_conversation,
    correct_response,
)
from app.features.chat.audio_nodes import (
    generate_ai_audio,
    generate_correction_audio,
)
from app.services.logging_config import get_logger


def get_prompt_helper(state: ChatState, langfuse_client: Langfuse) -> ChatPromptHelper:
    return ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )


def initialize_state(state: ChatState) -> Dict[str, Any]:
    logger = get_logger(__name__)

    student_level = state.get("student_level")
    foreign_language = state.get("foreign_language")
    native_language = state.get("native_language")
    tutor_gender = state.get("tutor_gender")

    logger.debug(
        "Initializing state",
        extra={
            "student_level": student_level,
            "foreign_language": foreign_language,
            "native_language": native_language,
            "tutor_gender": tutor_gender,
            "has_messages": len(state.get("messages", [])) > 0,
        },
    )

    if not all([student_level, foreign_language, native_language]):
        logger.error(
            "Missing required initialization parameters",
            extra={
                "student_level": student_level,
                "foreign_language": foreign_language,
                "native_language": native_language,
            },
        )
        raise ValueError(
            f"Missing required initialization parameters. "
            f"student_level={student_level}, "
            f"foreign_language={foreign_language}, "
            f"native_language={native_language}."
        )

    # Ensure pending fields exist (safe defaults)
    return {
        "student_level": student_level,
        "foreign_language": foreign_language,
        "native_language": native_language,
        "tutor_gender": tutor_gender,
        "summary": state.get("summary", ""),
        "corrections": state.get("corrections", {}),

        "pending_ai_audio_text": state.get("pending_ai_audio_text", "") or "",
        "pending_ai_audio_voice": state.get("pending_ai_audio_voice", "") or "",
        "pending_ai_audio_instructions": state.get("pending_ai_audio_instructions", None),

        "pending_correction_message_id": state.get("pending_correction_message_id", "") or "",
        "pending_correction_audio_text": state.get("pending_correction_audio_text", "") or "",
        "pending_correction_audio_voice": state.get("pending_correction_audio_voice", "") or "",
        "pending_correction_audio_instructions": state.get("pending_correction_audio_instructions", None),
    }


def route_after_init(state: ChatState) -> Literal["generate_initial_question", "continue_conversation"]:
    logger = get_logger(__name__)
    has_messages = len(state.get("messages", [])) > 0
    route = "continue_conversation" if has_messages else "generate_initial_question"
    logger.debug(
        "Routing after initialization",
        extra={"route": route, "has_messages": has_messages, "foreign_language": state.get("foreign_language")},
    )
    return route


def fanout_after_init(state: ChatState) -> Dict[str, Any]:
    return {}


def fanin_after_processing(state: ChatState) -> Dict[str, Any]:
    return {}


def create_chat_graph():
    workflow = StateGraph(ChatState)

    workflow.add_node("initialize_state", initialize_state)
    workflow.add_node("generate_initial_question", generate_initial_question)
    workflow.add_node("fanout_after_init", fanout_after_init)

    workflow.add_node("call_model", call_model)
    workflow.add_node("correct_response", correct_response)

    # Race-free: separate audio nodes
    workflow.add_node("generate_ai_audio", generate_ai_audio)
    workflow.add_node("generate_correction_audio", generate_correction_audio)

    workflow.add_node("fanin_after_processing", fanin_after_processing)
    workflow.add_node("summarize_conversation", summarize_conversation)

    workflow.add_edge(START, "initialize_state")

    workflow.add_conditional_edges(
        "initialize_state",
        route_after_init,
        {
            "generate_initial_question": "generate_initial_question",
            "continue_conversation": "fanout_after_init",
        },
    )

    workflow.add_edge("generate_initial_question", END)

    # Fanout (parallel)
    workflow.add_edge("fanout_after_init", "call_model")
    workflow.add_edge("fanout_after_init", "correct_response")

    # Each branch gets its own audio stage (no shared pending keys)
    workflow.add_edge("call_model", "generate_ai_audio")
    workflow.add_edge("correct_response", "generate_correction_audio")

    # Both converge
    workflow.add_edge("generate_ai_audio", "fanin_after_processing")
    workflow.add_edge("generate_correction_audio", "fanin_after_processing")

    # Summarization decision
    workflow.add_conditional_edges(
        "fanin_after_processing",
        should_summarize,
        {True: "summarize_conversation", False: END},
    )

    workflow.add_edge("summarize_conversation", END)

    return workflow

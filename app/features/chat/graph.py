"""LangGraph workflow for chat conversations"""

from typing import Literal, Dict, Any
from langfuse import Langfuse
from langgraph.graph import StateGraph, END, START

from app.features.chat.state import ChatState
from app.features.prompts.chat.prompt_utils import ChatPromptHelper
from app.features.chat.nodes import (
    generate_static_greeting,
    generate_llm_greeting,
    call_model,
    call_model_ask,
    should_summarize,
    summarize_conversation,
    correct_response,
    skip_correction,
    get_current_mode,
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
    current_mode = state.get("current_mode", "practice")
    current_ask_block_id = state.get("current_ask_block_id")

    logger.debug(
        "Initializing state",
        extra={
            "student_level": student_level,
            "foreign_language": foreign_language,
            "native_language": native_language,
            "tutor_gender": tutor_gender,
            "has_messages": len(state.get("messages", [])) > 0,
            "current_mode": current_mode,
            "current_ask_block_id": current_ask_block_id,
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
        
        # Mode tracking
        "current_mode": current_mode,
        "current_ask_block_id": current_ask_block_id,
        
        # Summaries (both legacy and mode-specific)
        "summary": state.get("summary", ""),
        "practice_summary": state.get("practice_summary", ""),
        "ask_summary": state.get("ask_summary", ""),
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


def route_by_mode(state: ChatState) -> Literal["practice", "ask"]:
    """Route to either practice or ask mode processing based on current mode."""
    logger = get_logger(__name__)
    mode = get_current_mode(state)
    logger.debug(
        "Routing by mode",
        extra={"mode": mode, "current_mode": state.get("current_mode")},
    )
    return mode


def fanout_after_init(state: ChatState) -> Dict[str, Any]:
    return {}


def fanin_after_processing(state: ChatState) -> Dict[str, Any]:
    return {}


def route_after_init_with_mode(state: ChatState) -> Literal["static_greeting", "llm_greeting", "practice", "ask"]:
    """
    Combined routing after initialization:
    - No messages + no user instructions: static greeting (fast, pre-generated audio)
    - No messages + has user instructions: LLM greeting (personalized, dynamic audio)
    - Has messages: route by mode (practice or ask)
    """
    logger = get_logger(__name__)
    has_messages = len(state.get("messages", [])) > 0
    
    if not has_messages:
        user_instructions = (state.get("user_instructions") or "").strip()
        if user_instructions:
            logger.debug("Routing to LLM greeting (has user instructions)")
            return "llm_greeting"
        else:
            logger.debug("Routing to static greeting (no user instructions)")
            return "static_greeting"
    
    mode = get_current_mode(state)
    logger.debug(
        "Routing by mode after init",
        extra={"mode": mode, "has_messages": has_messages},
    )
    return mode


def route_after_ai_audio(state: ChatState) -> Literal["end", "correct_response", "skip_correction"]:
    """
    Route after AI audio generation:
    - If only 1 message (AI greeting): end the graph
    - If more messages + practice mode: go to correction
    - If more messages + ask mode: skip correction
    """
    logger = get_logger(__name__)
    messages = state.get("messages", [])
    
    # If only 1 message, this is the initial greeting - end the graph
    if len(messages) == 1:
        logger.debug("Routing to END after greeting audio")
        return "end"
    
    # Otherwise, route based on mode for conversation
    mode = get_current_mode(state)
    if mode == "ask":
        logger.debug("Routing to skip_correction (ask mode)")
        return "skip_correction"
    else:
        logger.debug("Routing to correct_response (practice mode)")
        return "correct_response"


def create_chat_graph():
    workflow = StateGraph(ChatState)

    # Core nodes
    workflow.add_node("initialize_state", initialize_state)
    workflow.add_node("static_greeting", generate_static_greeting)
    workflow.add_node("llm_greeting", generate_llm_greeting)
    
    # Practice mode nodes
    workflow.add_node("call_model", call_model)
    workflow.add_node("correct_response", correct_response)
    
    # Ask mode nodes
    workflow.add_node("call_model_ask", call_model_ask)
    workflow.add_node("skip_correction", skip_correction)

    # Race-free: separate audio nodes (shared by both modes)
    workflow.add_node("generate_ai_audio", generate_ai_audio)
    workflow.add_node("generate_correction_audio", generate_correction_audio)

    workflow.add_node("fanin_after_processing", fanin_after_processing)
    workflow.add_node("summarize_conversation", summarize_conversation)

    # Start -> Initialize
    workflow.add_edge(START, "initialize_state")

    # After init: route based on messages and user instructions
    # - No messages + no instructions: static greeting (fast, pre-generated audio)
    # - No messages + has instructions: LLM greeting (personalized, needs audio generation)
    # - Has messages: route by mode (practice or ask)
    workflow.add_conditional_edges(
        "initialize_state",
        route_after_init_with_mode,
        {
            "static_greeting": "static_greeting",
            "llm_greeting": "llm_greeting",
            "practice": "call_model",
            "ask": "call_model_ask",
        },
    )
    
    # Static greeting ends immediately (uses pre-generated audio)
    workflow.add_edge("static_greeting", END)
    
    # LLM greeting needs dynamic audio generation
    workflow.add_edge("llm_greeting", "generate_ai_audio")

    # Practice mode flow: call_model -> generate_ai_audio
    workflow.add_edge("call_model", "generate_ai_audio")
    
    # Ask mode flow: call_model_ask -> generate_ai_audio (no correction)
    workflow.add_edge("call_model_ask", "generate_ai_audio")
    
    # After AI audio, route based on context:
    # - Initial greeting (1 message): END
    # - Practice mode: correct_response
    # - Ask mode: skip_correction
    workflow.add_conditional_edges(
        "generate_ai_audio",
        route_after_ai_audio,
        {
            "end": END,
            "correct_response": "correct_response",
            "skip_correction": "skip_correction",
        },
    )
    
    # Correction flows
    workflow.add_edge("correct_response", "generate_correction_audio")
    workflow.add_edge("skip_correction", "fanin_after_processing")
    workflow.add_edge("generate_correction_audio", "fanin_after_processing")

    # Summarization decision
    workflow.add_conditional_edges(
        "fanin_after_processing",
        should_summarize,
        {True: "summarize_conversation", False: END},
    )

    workflow.add_edge("summarize_conversation", END)

    return workflow

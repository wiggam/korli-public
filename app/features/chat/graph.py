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
    correct_response
)
from app.services.logging_config import get_logger


def get_prompt_helper(state: ChatState, langfuse_client: Langfuse) -> ChatPromptHelper:
    """
    Helper function to recreate ChatPromptHelper from persisted state fields.
    
    Since ChatPromptHelper is not serializable, we recreate it on-demand from
    the basic fields (student_level, foreign_language, native_language) that ARE persisted.
    
    Args:
        state: Current chat state with persisted language parameters
        langfuse_client: Langfuse client for loading prompts
        
    Returns:
        Recreated ChatPromptHelper instance
    """
    return ChatPromptHelper(
        student_level=state["student_level"],
        foreign_language=state["foreign_language"],
        native_language=state["native_language"],
        langfuse_client=langfuse_client,
    )


def initialize_state(state: ChatState) -> Dict[str, Any]:
    """
    Initialize node: Validate that required language parameters are present.
    
    For new conversations, provide:
    - student_level: CEFR level (A1, A2, B1, B2, C1, C2)
    - foreign_language: Language being learned
    - native_language: Student's native language
    - tutor_gender: Optional tutor gender preference (affects audio voice)
    
    For subsequent requests, these are loaded from the checkpoint automatically.
    
    Note: prompt_helper is NOT persisted - nodes should call get_prompt_helper(state)
    to recreate it on-demand from the persisted fields.
    
    Returns:
        Updated state with only serializable fields
    """
    logger = get_logger(__name__)
    
    # Get initialization parameters from state (loaded from checkpoint on subsequent requests)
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
        }
    )
    
    # Validate required fields
    if not all([student_level, foreign_language, native_language]):
        logger.error(
            "Missing required initialization parameters",
            extra={
                "student_level": student_level,
                "foreign_language": foreign_language,
                "native_language": native_language,
            }
        )
        raise ValueError(
            f"Missing required initialization parameters. "
            f"student_level={student_level}, "
            f"foreign_language={foreign_language}, "
            f"native_language={native_language}. "
            f"These should be provided on first request and loaded from checkpoint on subsequent requests."
        )
    
    # Return only serializable fields - these will be persisted to checkpoint
    # Nodes should call get_prompt_helper(state) to recreate the helper as needed
    return {
        "student_level": student_level,
        "foreign_language": foreign_language,
        "native_language": native_language,
        "tutor_gender": tutor_gender,
        "summary": state.get("summary", ""),
        "corrections": state.get("corrections", {})
    }

def route_after_init(state: ChatState) -> Literal["generate_initial_question", "continue_conversation"]:
    """
    Route after initialization based on conversation state.
    
    Returns:
        - "generate_initial_question" if new conversation (no messages)
        - "continue_conversation" if ongoing conversation (has messages)
    """
    logger = get_logger(__name__)
    has_messages = len(state.get("messages", [])) > 0
    
    route = "continue_conversation" if has_messages else "generate_initial_question"
    logger.debug(
        "Routing after initialization",
        extra={
            "route": route,
            "has_messages": has_messages,
            "foreign_language": state.get("foreign_language"),
        }
    )
    
    return route

def fanout_after_init(state: ChatState) -> Dict[str, Any]:
    # No state changes; existence of edges below triggers both branches
    return {}

def fanin_after_processing(state: ChatState) -> Dict[str, Any]:
    # No state changes; existence of edges below triggers both branches
    return {}


def create_chat_graph():
    """
    Create and compile the chat conversation graph.
    
    This graph uses ASYNC nodes for LLM operations, enabling concurrent
    request handling and better API performance.
    
    Graph Flow:
    
    New Conversation:
    1. START -> initialize_state (set up prompt_helper)
    2. initialize_state -> generate_initial_question (async - generates opening question)
    3. -> END
    
    Ongoing Conversation:
    1. START -> initialize_state (already has prompt_helper)
    2. initialize_state -> fanout_after_init (fan-out point)
    3. Parallel execution:
       - call_model (async - generate AI response)
       - correct_response (async - correct user's previous message)
    4. Both converge -> fanin_after_processing
    5. fanin_after_processing -> check if summarization needed
       - If yes: summarize_conversation (async) -> END
       - If no: END
    
    Usage:
        # Async invocation (recommended for APIs)
        result = await chat_graph.ainvoke(input_state)
        
        # Streaming (async)
        async for event in chat_graph.astream(input_state):
            # Events are handled by streaming presenter
            pass
    
    Returns:
        Compiled StateGraph ready for async invocation
    """
    # Initialize the graph with ChatState
    workflow = StateGraph(ChatState)
    
    # Add nodes
    workflow.add_node("initialize_state", initialize_state)
    workflow.add_node("generate_initial_question", generate_initial_question)
    workflow.add_node("fanout_after_init", fanout_after_init)
    workflow.add_node("correct_response", correct_response)
    workflow.add_node("call_model", call_model)
    workflow.add_node("fanin_after_processing", fanin_after_processing)
    workflow.add_node("summarize_conversation", summarize_conversation)
    
    # Set entry point to initialization
    workflow.add_edge(START, "initialize_state")
    
    # After initialization, route to validation or model based on conversation state
    workflow.add_conditional_edges(
        "initialize_state",
        route_after_init,
        {
            "generate_initial_question": "generate_initial_question",
            "continue_conversation": "fanout_after_init"
        }
    )
    
    # After generating initial question, end (return to user for response)
    workflow.add_edge("generate_initial_question", END)
    
    # After init fan out - respond and correct user response in parallel
    workflow.add_edge("fanout_after_init", "call_model")
    workflow.add_edge("fanout_after_init", "correct_response")

    # Both branches converge on apply_correction
    workflow.add_edge("call_model", "fanin_after_processing")
    workflow.add_edge("correct_response", "fanin_after_processing")
    
    # After applying correction, check if we need to summarize
    workflow.add_conditional_edges(
        "fanin_after_processing",
        should_summarize,
        {
            True: "summarize_conversation",   # Need to summarize
            False: END                        # No summary needed, return to user
        }
    )
    
    # After summarization, end (return to user for next response)
    workflow.add_edge("summarize_conversation", END)
    
    # Return the uncompiled workflow for runtime compilation with checkpointer
    return workflow




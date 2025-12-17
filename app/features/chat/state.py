from typing import TypedDict, Annotated, Optional, Any, Dict, Literal
from langgraph.graph import MessagesState


# Type alias for chat mode
ChatMode = Literal["practice", "ask"]


def preserve_existing(existing: Optional[Any], new: Optional[Any]) -> Optional[Any]:
    return new if new is not None else existing


def merge_dicts(existing: Optional[Dict], new: Optional[Dict]) -> Dict:
    if existing is None:
        return new or {}
    if new is None:
        return existing
    return {**existing, **new}


class CorrectionRecord(TypedDict, total=False):
    corrected_message: str
    translation: str
    corrected: bool
    audio_url: Optional[str]


class ChatState(MessagesState):
    # Initialization parameters
    student_level: Annotated[Optional[str], preserve_existing]
    foreign_language: Annotated[Optional[str], preserve_existing]
    native_language: Annotated[Optional[str], preserve_existing]
    tutor_gender: Annotated[Optional[Literal["male", "female"]], preserve_existing]
    student_gender: Annotated[Optional[Literal["male", "female"]], preserve_existing]
    user_instructions: Annotated[Optional[str], preserve_existing]

    # Mode tracking
    current_mode: Annotated[Optional[ChatMode], preserve_existing]
    current_ask_block_id: Annotated[Optional[str], preserve_existing]

    # Core state - separate summaries for practice and ask modes
    summary: str  # Legacy/practice summary (kept for backwards compatibility)
    practice_summary: str
    ask_summary: str
    corrections: Annotated[Dict[str, CorrectionRecord], merge_dicts]

    # Pending AI audio (set by call_model/call_model_ask, consumed by generate_ai_audio)
    pending_ai_audio_text: str
    pending_ai_audio_voice: str
    pending_ai_audio_instructions: Optional[str]

    # Pending correction audio (set by correct_response, consumed by generate_correction_audio)
    pending_correction_message_id: str
    pending_correction_audio_text: str
    pending_correction_audio_voice: str
    pending_correction_audio_instructions: Optional[str]

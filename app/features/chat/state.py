from typing import TypedDict, Annotated, Optional, Any, Dict, Literal
from langgraph.graph import MessagesState


def preserve_existing(existing: Optional[Any], new: Optional[Any]) -> Optional[Any]:
    """Reducer that preserves existing value if new value is None."""
    return new if new is not None else existing


def merge_dicts(existing: Optional[Dict], new: Optional[Dict]) -> Dict:
    """Reducer that merges new dict entries into existing dict."""
    if existing is None:
        return new or {}
    if new is None:
        return existing
    return {**existing, **new}


def preserve_pending(existing: Optional[Any], new: Optional[Any]) -> Optional[Any]:
    """
    Reducer for "pending" fields.

    Keep pending values unless a node explicitly updates them.
    - If update omits field (new is None): keep existing
    - If update provides a value (including empty string): use new

    Clearing convention:
    - For string pending fields: clear with "" (empty string)
    - For optional fields: clear with None
    """
    return existing if new is None else new


class CorrectionRecord(TypedDict, total=False):
    corrected_message: str
    translation: str
    corrected: bool
    audio_url: Optional[str]


class ChatState(MessagesState):
    """
    State management for language learning conversations.
    """
    # Initialization parameters (persist across requests)
    student_level: Annotated[Optional[str], preserve_existing]
    foreign_language: Annotated[Optional[str], preserve_existing]
    native_language: Annotated[Optional[str], preserve_existing]
    tutor_gender: Annotated[Optional[Literal["male", "female"]], preserve_existing]
    student_gender: Annotated[Optional[Literal["male", "female"]], preserve_existing]

    # Core state (persisted)
    summary: str
    corrections: Annotated[Dict[str, CorrectionRecord], merge_dicts]

    # ─────────────────────────────────────────────
    # Pending AI audio (for call_model output)
    # ─────────────────────────────────────────────
    pending_ai_audio_text: Annotated[Optional[str], preserve_pending]
    pending_ai_audio_voice: Annotated[Optional[str], preserve_pending]
    pending_ai_audio_instructions: Annotated[Optional[str], preserve_pending]

    # ─────────────────────────────────────────────
    # Pending correction audio (for correct_response output)
    # ─────────────────────────────────────────────
    pending_correction_message_id: Annotated[Optional[str], preserve_pending]
    pending_correction_audio_text: Annotated[Optional[str], preserve_pending]
    pending_correction_audio_voice: Annotated[Optional[str], preserve_pending]
    pending_correction_audio_instructions: Annotated[Optional[str], preserve_pending]

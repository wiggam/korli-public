"""Configuration settings for chat feature"""

from typing import Final

# Summary Configuration - Practice Mode
MESSAGES_BEFORE_SUMMARY: Final[int] = 30
"""Trigger summarization when message count exceeds this threshold (legacy/practice)"""

PRACTICE_MESSAGES_BEFORE_SUMMARY: Final[int] = 30
"""Trigger summarization for practice mode messages"""

PRACTICE_MESSAGES_TO_KEEP: Final[int] = 20
"""Number of recent practice messages to keep after summarization"""

# Summary Configuration - Ask Mode
ASK_MESSAGES_BEFORE_SUMMARY: Final[int] = 20
"""Trigger summarization for ask mode messages (lower threshold since ask is auxiliary)"""

ASK_MESSAGES_TO_KEEP: Final[int] = 10
"""Number of recent ask messages to keep after summarization"""

# Legacy alias
MESSAGES_TO_KEEP: Final[int] = 20
"""Number of recent messages to keep after summarization"""


# Audio Configuration
GENDER_TO_VOICE = {"male": "ash", "female": "shimmer"}


# Audio Instructions
AI_AUDIO_INSTRUCTIONS = "You are a friendly and natural-sounding foreign language tutor. Speak clearly, with accurate pronunciation and a warm tone. Emphasize correct intonation for learners."
USER_CORRECTION_AUDIO_INSTRUCTIONS = "Read the sentence naturally and clearly, focusing on pronunciation accuracy and rhythm. Maintain a neutral tone suitable for pronunciation practice."
ASK_MODE_AUDIO_INSTRUCTIONS = "Speak clearly and helpfully as a language tutor answering a student's question. Use a warm, informative tone."

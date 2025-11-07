"""Configuration settings for chat feature"""

from typing import Final

# Summary Configuration
MESSAGES_BEFORE_SUMMARY: Final[int] = 30
"""Trigger summarization when message count exceeds this threshold"""

MESSAGES_TO_KEEP: Final[int] = 20
"""Number of recent messages to keep after summarization"""


# Audio Configuration
GENDER_TO_VOICE = {"male": "ash", "female": "shimmer"}


# Audio Instructions
AI_AUDIO_INSTRUCTIONS = "You are a friendly and natural-sounding foreign language tutor. Speak clearly, with accurate pronunciation and a warm tone. Emphasize correct intonation for learners."
USER_CORRECTION_AUDIO_INSTRUCTIONS = "Read the sentence naturally and clearly, focusing on pronunciation accuracy and rhythm. Maintain a neutral tone suitable for pronunciation practice."

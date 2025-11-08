"""
Audio Services Module
---------------------
Provides TTS, STT, and Supabase upload functionality.
Session management handled by FastAPI lifespan.
"""

from .openai_audio import generate_speech, transcribe_audio
from .supabase_upload import upload_audio_to_supabase
from .pipeline import generate_audio

__all__ = [
    "generate_speech",
    "transcribe_audio", 
    "upload_audio_to_supabase",
    "generate_audio",
]


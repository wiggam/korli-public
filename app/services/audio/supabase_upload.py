"""
Shared Supabase Upload Utility

This module provides a unified Supabase upload function that can be used by 
all audio services (Google TTS, OpenAI TTS, etc.) to avoid code duplication.

Concurrency management: Uses centralized semaphore system to control concurrent uploads.
Session management: Handled by FastAPI lifespan.
"""

from __future__ import annotations

import os
import asyncio
from typing import Optional

import aiohttp
from asyncio import timeout as aio_timeout
from tenacity import (
    retry, stop_after_attempt, wait_exponential, retry_if_exception_type
)

from ..concurrency import supabase_limits

# ───────────────────────────────────────
# Config & Constants
# ───────────────────────────────────────

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
BUCKET_NAME = "audio-bucket"

REQUEST_TIMEOUT = 30
MAX_RETRIES = 5

# ───────────────────────────────────────
# Supabase upload helper
# ───────────────────────────────────────

@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
)
async def upload_audio_to_supabase(session: aiohttp.ClientSession, audio_bytes: bytes, filename: str, *, upsert: bool = False) -> str:
    """
    Uploads audio file to Supabase and returns a URL.
    
    Parameters
    ----------
    session : aiohttp.ClientSession
        The aiohttp session to use (from app.state)
    audio_bytes : bytes
        Audio data to upload
    filename : str
        Target filename in the bucket (e.g., "greetings/hello.mp3")
    upsert : bool
        If True, overwrite existing file; if False, fail if file exists
        
    Returns
    -------
    str
        Public URL to the uploaded audio file
    
    Uses centralized concurrency management to control upload rate.
    """
    async with supabase_limits():
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY")

        url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{filename}"
        headers = {
            # New keys: use the Secret key on the server
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "apikey": SUPABASE_KEY,  # recommended for REST calls
            "Content-Type": "audio/mpeg",
            "Cache-Control": "public, max-age=31536000",
        }
        if upsert:
            headers["x-upsert"] = "true"

        async with aio_timeout(REQUEST_TIMEOUT):
            async with session.put(url, data=audio_bytes, headers=headers) as resp:
                if not (200 <= resp.status < 300):
                    error_text = await resp.text()
                    raise RuntimeError(f"Supabase upload failed ({resp.status}): {error_text}")

        return f"{SUPABASE_URL}/storage/v1/object/public/{BUCKET_NAME}/{filename}"

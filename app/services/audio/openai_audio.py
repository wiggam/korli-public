# app/services/audio/openai_audio.py
from __future__ import annotations

import os
from typing import Optional
from asyncio import timeout as aio_timeout, TimeoutError as AsyncioTimeoutError

import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from langfuse import observe  # ✅ v3+

from .config import TTS_MODEL, STT_MODEL
from ..concurrency import openai_limits

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
REQUEST_TIMEOUT = 30
MAX_RETRIES     = 5


@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((aiohttp.ClientError, AsyncioTimeoutError))
)
async def _tts_generate(
    session: aiohttp.ClientSession,
    text: str,
    voice: str = "alloy",
    model: str = TTS_MODEL,
    speed: float = 1.0,
    instructions: Optional[str] = None
) -> bytes:
    url = "https://api.openai.com/v1/audio/speech"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": model,
        "input": text,
        "voice": voice,
        "speed": speed
    }
    if instructions:
        payload["instructions"] = instructions

    async with aio_timeout(REQUEST_TIMEOUT):
        async with session.post(url, headers=headers, json=payload) as r:
            if r.status != 200:
                raise RuntimeError(f"OpenAI TTS {r.status}: {await r.text()}")
            return await r.read()


@observe(as_type="span", name="openai.tts")  # ✅ shows as its own span inside the trace
async def generate_speech(
    session: aiohttp.ClientSession,
    text: str,
    *,
    voice: str = "alloy",
    model: str = TTS_MODEL,
    speed: float = 1.0,
    instructions: Optional[str] = None
) -> bytes:
    # You can add minimal metadata (avoid logging full text if you don’t want it in traces)
    # observe() will capture args by default depending on your SDK/settings.
    async with openai_limits():
        return await _tts_generate(
            session,
            text,
            voice=voice,
            model=model,
            speed=speed,
            instructions=instructions,
        )


@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((aiohttp.ClientError, AsyncioTimeoutError))
)
async def _whisper(
    session: aiohttp.ClientSession,
    bytes_data: bytes,
    lang_code: str | None = None,
    prompt: str | None = None,
    model: str = STT_MODEL,
    content_type: str | None = None
) -> str:
    url = "https://api.openai.com/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}"}

    if content_type and "webm" in content_type:
        filename = "speech.webm"
        ct = "audio/webm"
    elif content_type and "wav" in content_type:
        filename = "speech.wav"
        ct = "audio/wav"
    elif content_type and "ogg" in content_type:
        filename = "speech.ogg"
        ct = "audio/ogg"
    else:
        filename = "speech.mp3"
        ct = "audio/mpeg"

    form = aiohttp.FormData()
    form.add_field("model", model)
    form.add_field("file", bytes_data, filename=filename, content_type=ct)
    if lang_code:
        form.add_field("language", lang_code)
    if prompt:
        form.add_field("prompt", prompt)

    async with aio_timeout(REQUEST_TIMEOUT):
        async with session.post(url, headers=headers, data=form) as r:
            if r.status != 200:
                raise RuntimeError(f"Whisper {r.status}: {await r.text()}")
            data = await r.json()
            return data["text"]


@observe(as_type="span", name="openai.stt")
async def transcribe_audio(
    session: aiohttp.ClientSession,
    audio: bytes,
    *,
    lang_code: str | None = None,
    prompt: str | None = None,
    content_type: str | None = None
) -> str:
    async with openai_limits():
        return await _whisper(
            session,
            audio,
            lang_code=lang_code,
            prompt=prompt,
            content_type=content_type,
        )

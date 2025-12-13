# app/services/audio/supabase_upload.py
from __future__ import annotations

import os
import asyncio
import aiohttp
from asyncio import timeout as aio_timeout
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from langfuse import observe

from ..concurrency import supabase_limits

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")
BUCKET_NAME = "audio-bucket"

REQUEST_TIMEOUT = 30
MAX_RETRIES = 5


@retry(
    stop=stop_after_attempt(MAX_RETRIES),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    retry=retry_if_exception_type((aiohttp.ClientError, asyncio.TimeoutError)),
)
@observe(as_type="span", name="supabase.upload_audio")
async def upload_audio_to_supabase(
    session: aiohttp.ClientSession,
    audio_bytes: bytes,
    filename: str,
    *,
    upsert: bool = False
) -> str:
    async with supabase_limits():
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY")

        url = f"{SUPABASE_URL}/storage/v1/object/{BUCKET_NAME}/{filename}"
        headers = {
            "Authorization": f"Bearer {SUPABASE_KEY}",
            "apikey": SUPABASE_KEY,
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

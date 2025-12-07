# app/services/concurrency.py
from __future__ import annotations
import asyncio
import os
from contextlib import AsyncExitStack
from typing import Optional

# ============================================================================
# TUNABLES: Adjust these constants to control concurrency limits
# ============================================================================
OPENAI_LIMIT        = int(os.getenv("OPENAI_LIMIT", "50"))    # OpenAI API (LLM + TTS/STT)
SUPABASE_LIMIT      = int(os.getenv("SUPABASE_LIMIT", "10"))  # Supabase (uploads / list / remove)


# ---- lazy-initialized semaphores (created on first use in the running event loop) ----
# NOTE: asyncio.Semaphore must be created within a running event loop (Python 3.10+)
# Creating them at module import time can cause intermittent deadlocks/failures
_openai_sem: Optional[asyncio.Semaphore] = None
_supabase_sem: Optional[asyncio.Semaphore] = None


def _get_openai_sem() -> asyncio.Semaphore:
    """Get or create the OpenAI semaphore in the current event loop."""
    global _openai_sem
    if _openai_sem is None:
        _openai_sem = asyncio.Semaphore(OPENAI_LIMIT)
    return _openai_sem


def _get_supabase_sem() -> asyncio.Semaphore:
    """Get or create the Supabase semaphore in the current event loop."""
    global _supabase_sem
    if _supabase_sem is None:
        _supabase_sem = asyncio.Semaphore(SUPABASE_LIMIT)
    return _supabase_sem


class _SemCtx:
    def __init__(self, sem: asyncio.Semaphore): self.sem = sem
    async def __aenter__(self): await self.sem.acquire()
    async def __aexit__(self, *exc): self.sem.release()

class LimitGroup:
    """
    Acquire multiple semaphores in a fixed order to avoid deadlocks:
      GLOBAL -> SERVICE -> (optional) PER-USER
    Usage:
        async with LimitGroup(sem1, sem2):
            ...
    """
    def __init__(self, *sems: asyncio.Semaphore):
        self._sems = sems
        self._stack = AsyncExitStack()

    async def __aenter__(self):
        await self._stack.__aenter__()
        for sem in self._sems:
            await self._stack.enter_async_context(_SemCtx(sem))
        return self

    async def __aexit__(self, *exc):
        return await self._stack.__aexit__(*exc)

# Convenience factories (keeps call sites tidy)
def openai_limits() -> LimitGroup:
    return LimitGroup(_get_openai_sem())

def supabase_limits() -> LimitGroup:
    return LimitGroup(_get_supabase_sem())

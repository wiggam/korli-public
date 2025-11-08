# app/services/concurrency.py
from __future__ import annotations
import asyncio
from contextlib import AsyncExitStack
from collections import defaultdict
from typing import Dict

# ============================================================================
# TUNABLES: Adjust these constants to control concurrency limits
# ============================================================================
# TODO: Move these to environment variables for runtime configuration
# 
OPENAI_LIMIT        = 25    # OpenAI API (LLM + TTS/STT)
SUPABASE_LIMIT      = 10    # Supabase (uploads / list / remove)
# ============================================================================

# ---- global pools (process-scoped) ----
OPENAI_SEM   = asyncio.Semaphore(OPENAI_LIMIT)
SUPABASE_SEM = asyncio.Semaphore(SUPABASE_LIMIT)

class _SemCtx:
    def __init__(self, sem: asyncio.Semaphore): self.sem = sem
    async def __aenter__(self): await self.sem.acquire()
    async def __aexit__(self, *exc): self.sem.release()

class LimitGroup:
    """
    Acquire multiple semaphores in a fixed order to avoid deadlocks:
      GLOBAL -> SERVICE -> (optional) PER-USER
    Usage:
        async with LimitGroup(GLOBAL_SEM, OPENAI_SEM, _per_user_audio[user_id]):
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
    return LimitGroup(OPENAI_SEM)

def supabase_limits() -> LimitGroup:
    return LimitGroup(SUPABASE_SEM)

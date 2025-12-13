# app/interfaces/streaming_presenter.py
import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Any, Optional

FIELD_FOREIGN = "foreign_language_message"


def _emit_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def _emit(queue: asyncio.Queue[str], event: str, payload: Dict[str, Any]):
    await queue.put(_emit_sse(event, payload))

def _msg_content(msg: Any) -> Optional[str]:
    if msg is None:
        return None
    if isinstance(msg, dict):
        return msg.get("content")
    return getattr(msg, "content", None)

def _msg_additional_kwargs(msg: Any) -> Dict[str, Any]:
    if msg is None:
        return {}
    if isinstance(msg, dict):
        ak = msg.get("additional_kwargs") or {}
        return ak if isinstance(ak, dict) else {}
    ak = getattr(msg, "additional_kwargs", None) or {}
    return ak if isinstance(ak, dict) else {}


@asynccontextmanager
async def consolidated_stream(
    graph,
    state: Dict[str, Any],
    config: Dict[str, Any],
) -> AsyncIterator[AsyncIterator[str]]:
    """
    Streaming contract:

    STREAMED (steady):
      - assistant_start
      - assistant_delta (foreign text only)

    EMITTED ONCE AFTER COMPLETION:
      - assistant_end (final text + translation + audio_url)
      - correction (final corrected payload + audio_url)

    NEVER STREAMED:
      - correction deltas
      - translations
      - audio URLs
    """

    q: asyncio.Queue[str] = asyncio.Queue()
    assistant_id = str(uuid.uuid4())

    # ── steady streaming knobs ─────────────────────────────
    STEADY_INTERVAL_MS = 80
    MAX_CHARS_PER_TICK = 6
    # ───────────────────────────────────────────────────────

    sent_foreign = ""
    pending_foreign = ""
    pending_lock = asyncio.Lock()

    assistant_started = False
    assistant_end_sent = False

    # final payload buffers
    final_ai_text: Optional[str] = None
    final_ai_translation: Optional[str] = None
    final_ai_audio_url: Optional[str] = None
    final_correction_payload: Optional[Dict[str, Any]] = None

    async def _buffer_foreign(full_text: str):
        nonlocal pending_foreign, sent_foreign
        if len(full_text) <= len(sent_foreign):
            return
        async with pending_lock:
            pending_foreign += full_text[len(sent_foreign):]

    async def _flush_pending():
        nonlocal sent_foreign, pending_foreign
        async with pending_lock:
            if not pending_foreign:
                return
            await _emit(
                q,
                "assistant_delta",
                {
                    "id": assistant_id,
                    "channel": "foreign",
                    "text": pending_foreign,
                },
            )
            sent_foreign += pending_foreign
            pending_foreign = ""

    async def steady_flusher():
        nonlocal sent_foreign, pending_foreign, assistant_end_sent
        try:
            while True:
                async with pending_lock:
                    done = assistant_end_sent and not pending_foreign
                    chunk = pending_foreign[:MAX_CHARS_PER_TICK]
                    if chunk:
                        pending_foreign = pending_foreign[len(chunk):]
                        sent_foreign += chunk
                    else:
                        chunk = ""

                if chunk:
                    await _emit(
                        q,
                        "assistant_delta",
                        {
                            "id": assistant_id,
                            "channel": "foreign",
                            "text": chunk,
                        },
                    )

                if done:
                    return

                await asyncio.sleep(STEADY_INTERVAL_MS / 1000)
        except asyncio.CancelledError:
            return

    async def pump():
        nonlocal assistant_started, assistant_end_sent
        nonlocal final_ai_text, final_ai_translation, final_ai_audio_url
        nonlocal final_correction_payload


        await _emit(q, "thread", {"thread_id": config["configurable"]["thread_id"]})
        flusher_task = asyncio.create_task(steady_flusher())

        try:
            async for ev in graph.astream_events(state, config=config, version="v2"):
                name = ev.get("event") or ev.get("name")
                meta = ev.get("metadata") or {}
                node = meta.get("langgraph_node")

                # ── AI generation ─────────────────────────────
                if node == "call_model":
                    if name == "on_chain_start" and not assistant_started:
                        assistant_started = True
                        await _emit(
                            q,
                            "assistant_start",
                            {"id": assistant_id, "node": "call_model"},
                        )

                    if name == "on_chain_end":
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            final_ai_text = ai.content
                            final_ai_translation = ai.additional_kwargs.get("translation")
                            await _buffer_foreign(final_ai_text)
                        except Exception:
                            pass

                # ── AI audio finished ─────────────────────────
                if node == "generate_ai_audio" and name == "on_chain_end":
                    out = (ev.get("data") or {}).get("output") or {}
                    final_ai_audio_url = out.get("ai_audio_url") or out.get("audio_url") or final_ai_audio_url



                # ── correction audio finished ─────────────────
                if node == "generate_correction_audio" and name == "on_chain_end":
                    out = ev["data"]["output"] or {}
                    corr = out.get("corrections") or {}
                    for target_id, payload in corr.items():
                        if isinstance(payload, dict):
                            final_correction_payload = {
                                "target_id": target_id,
                                "corrected_message": payload.get("corrected_message") or "",
                                "translation": payload.get("translation") or "",
                                "audio_url": payload.get("audio_url"),
                                "corrected": bool(payload.get("corrected")),
                            }

            # ── final flush & emit ─────────────────────────
            await _flush_pending()

            if final_ai_text is not None:
                await _emit(
                    q,
                    "assistant_end",
                    {
                        "id": assistant_id,
                        "ai_message": final_ai_text,
                        "translation": final_ai_translation,
                        "audio_url": final_ai_audio_url,
                    },
                )

            if final_correction_payload:
                await _emit(q, "correction", final_correction_payload)

            await _emit(q, "done", {"ok": True})

        except Exception as e:
            await _emit(
                q,
                "error",
                {"type": type(e).__name__, "message": str(e) or "Unknown error"},
            )
        finally:
            assistant_end_sent = True
            flusher_task.cancel()
            await q.put("")

    task = asyncio.create_task(pump())

    async def gen():
        while True:
            item = await q.get()
            if not item:
                break
            yield item

    try:
        yield gen()
    finally:
        task.cancel()

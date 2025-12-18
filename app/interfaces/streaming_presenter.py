# app/interfaces/streaming_presenter.py
import asyncio
import json
import uuid
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Any, Optional

logger = logging.getLogger(__name__)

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
      - assistant_start (includes mode, ask_block_id)
      - assistant_delta (text only, includes mode, ask_block_id)

    EMITTED ONCE AFTER COMPLETION:
      - assistant_end (final text + translation + audio_url + mode + ask_block_id)
      - correction (final corrected payload + audio_url) - only for practice mode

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

    # Mode tracking (from state or AI message)
    current_mode: str = state.get("current_mode", "practice")
    current_ask_block_id: Optional[str] = state.get("current_ask_block_id")

    # final payload buffers
    final_ai_text: Optional[str] = None
    final_ai_translation: Optional[str] = None
    final_ai_audio_url: Optional[str] = None
    final_correction_payload: Optional[Dict[str, Any]] = None

    async def _buffer_foreign(full_text: str):
        nonlocal pending_foreign, sent_foreign
        async with pending_lock:
            # Calculate total processed = sent + pending (to avoid duplicates)
            total_processed = len(sent_foreign) + len(pending_foreign)
            if len(full_text) <= total_processed:
                return
            # Only add truly new text
            pending_foreign += full_text[total_processed:]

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
                    "mode": current_mode,
                    "ask_block_id": current_ask_block_id,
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
                            "mode": current_mode,
                            "ask_block_id": current_ask_block_id,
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
        nonlocal current_mode, current_ask_block_id

        # Track which nodes we're streaming from (for real-time token streaming)
        streaming_nodes = {"call_model", "call_model_ask", "llm_greeting"}
        # Track accumulated streamed text
        streamed_text = ""
        # Track if we've completed streaming the primary response (to ignore translation LLM calls)
        primary_response_complete = False
        # Track the run_id of the first LLM call to only stream from it
        streaming_run_id: Optional[str] = None

        await _emit(q, "thread", {"thread_id": config["configurable"]["thread_id"]})
        flusher_task = asyncio.create_task(steady_flusher())

        try:
            async for ev in graph.astream_events(state, config=config, version="v2"):
                name = ev.get("event") or ev.get("name")
                meta = ev.get("metadata") or {}
                node = meta.get("langgraph_node")
                run_id = ev.get("run_id")

                # ── Track when primary LLM response starts ─────
                if name == "on_chat_model_start" and node in streaming_nodes and not primary_response_complete:
                    if streaming_run_id is None:
                        # This is the first (primary) LLM call - track its run_id
                        streaming_run_id = run_id

                # ── Track when primary LLM response ends ─────
                if name == "on_chat_model_end" and node in streaming_nodes:
                    if run_id == streaming_run_id:
                        # The primary response LLM call has completed
                        # Stop accepting tokens (translation call will follow)
                        primary_response_complete = True

                # ── Real-time token streaming from LLM ─────────
                # Only capture tokens from the PRIMARY LLM call (not translation)
                if name == "on_chat_model_stream" and node in streaming_nodes:
                    # Only stream if this is the primary response call
                    if not primary_response_complete and run_id == streaming_run_id:
                        try:
                            chunk = ev.get("data", {}).get("chunk")
                            if chunk:
                                # Extract token content from AIMessageChunk
                                token = getattr(chunk, "content", "") or ""
                                if token:
                                    streamed_text += token
                                    await _buffer_foreign(streamed_text)
                        except Exception:
                            pass

                # ── Static greeting (pre-generated audio) ─────
                if node == "static_greeting":
                    if name == "on_chain_start" and not assistant_started:
                        assistant_started = True
                        current_mode = "practice"
                        await _emit(
                            q,
                            "assistant_start",
                            {
                                "id": assistant_id,
                                "node": "static_greeting",
                                "mode": current_mode,
                                "ask_block_id": None,
                            },
                        )

                    if name == "on_chain_end":
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            final_ai_text = ai.content
                            final_ai_translation = ai.additional_kwargs.get("translation")
                            # Static greeting has pre-generated audio URL
                            final_ai_audio_url = ai.additional_kwargs.get("audio_url")
                            await _buffer_foreign(final_ai_text)
                        except Exception:
                            pass

                # ── LLM greeting (dynamic audio) ───────────────
                if node == "llm_greeting":
                    if name == "on_chain_start" and not assistant_started:
                        assistant_started = True
                        current_mode = "practice"
                        # Reset streaming state for new node
                        streamed_text = ""
                        primary_response_complete = False
                        streaming_run_id = None
                        await _emit(
                            q,
                            "assistant_start",
                            {
                                "id": assistant_id,
                                "node": "llm_greeting",
                                "mode": current_mode,
                                "ask_block_id": None,
                            },
                        )

                    if name == "on_chain_end":
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            final_ai_text = ai.content
                            final_ai_translation = ai.additional_kwargs.get("translation")
                            # Only buffer if we didn't stream (fallback)
                            if not streamed_text:
                                await _buffer_foreign(final_ai_text)
                        except Exception:
                            pass

                # ── AI generation (practice mode) ─────────────
                if node == "call_model":
                    if name == "on_chain_start" and not assistant_started:
                        assistant_started = True
                        current_mode = "practice"
                        # Reset streaming state for new node
                        streamed_text = ""
                        primary_response_complete = False
                        streaming_run_id = None
                        await _emit(
                            q,
                            "assistant_start",
                            {
                                "id": assistant_id,
                                "node": "call_model",
                                "mode": current_mode,
                                "ask_block_id": None,
                            },
                        )

                    if name == "on_chain_end":
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            final_ai_text = ai.content
                            final_ai_translation = ai.additional_kwargs.get("translation")
                            # Only buffer if we didn't stream (fallback)
                            if not streamed_text:
                                await _buffer_foreign(final_ai_text)
                        except Exception:
                            pass

                # ── AI generation (ask mode) ───────────────────
                if node == "call_model_ask":
                    if name == "on_chain_start" and not assistant_started:
                        assistant_started = True
                        current_mode = "ask"
                        # Reset streaming state for new node
                        streamed_text = ""
                        primary_response_complete = False
                        streaming_run_id = None
                        await _emit(
                            q,
                            "assistant_start",
                            {
                                "id": assistant_id,
                                "node": "call_model_ask",
                                "mode": current_mode,
                                "ask_block_id": current_ask_block_id,
                            },
                        )

                    if name == "on_chain_end":
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            final_ai_text = ai.content
                            # Ask mode doesn't have translation
                            final_ai_translation = None
                            # Update ask_block_id from AI message if present
                            ai_kwargs = _msg_additional_kwargs(ai)
                            if ai_kwargs.get("ask_block_id"):
                                current_ask_block_id = ai_kwargs["ask_block_id"]
                            # Only buffer if we didn't stream (fallback)
                            if not streamed_text:
                                await _buffer_foreign(final_ai_text)
                        except Exception:
                            pass

                # ── AI audio finished ─────────────────────────
                if node == "generate_ai_audio" and name == "on_chain_end":
                    try:
                        out = (ev.get("data") or {}).get("output")
                        logger.debug(f"generate_ai_audio output type: {type(out)}, value: {out}")
                        if isinstance(out, dict):
                            final_ai_audio_url = out.get("ai_audio_url") or out.get("audio_url") or final_ai_audio_url
                        # Ignore routing strings (e.g., "end", "correct_response", "practice")
                        # These are conditional edge return values, not node outputs
                    except Exception as e:
                        logger.exception(f"Error extracting AI audio URL: {e}")



                # ── correction audio finished (practice mode only) ─────
                if node == "generate_correction_audio" and name == "on_chain_end":
                    try:
                        out = (ev.get("data") or {}).get("output")
                        if isinstance(out, dict):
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
                    except Exception:
                        pass  # Ignore errors extracting correction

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
                        "mode": current_mode,
                        "ask_block_id": current_ask_block_id,
                    },
                )

            # Only emit correction for practice mode
            if final_correction_payload and current_mode == "practice":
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

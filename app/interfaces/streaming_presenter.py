# app/interfaces/streaming_presenter.py
import asyncio, json, uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator, Dict, Any, Optional

# We only stream the foreign text now. Translation is not streamed.
FIELD_FOREIGN = "foreign_language_message"

def _emit_sse(event: str, payload: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

async def _emit(queue: asyncio.Queue[str], event: str, payload: Dict[str, Any]):
    await queue.put(_emit_sse(event, payload))

@asynccontextmanager
async def consolidated_stream(graph, state: Dict[str, Any], config: Dict[str, Any]) -> AsyncIterator[AsyncIterator[str]]:
    """
    Curated SSE stream (v1.1):
      - thread
      - debug (stage markers)
      - assistant_start / assistant_delta(channel=foreign) / assistant_end (single emission)
      - correction (rolled-up correction object)
      - initial_message (for initialize_state path)
      - error, done
    """
    q: asyncio.Queue[str] = asyncio.Queue()
    assistant_id = str(uuid.uuid4())

    # Streaming state for parsing structured-output JSON tokens (foreign only)
    json_buf = ""                 # raw JSON token stream from the model
    in_field: Optional[str] = None  # currently parsed field ("foreign" or None)

    # Accumulated text already sent to FE (foreign only)
    sent_foreign = ""

    async def _push_delta_foreign(full_text: str):
        nonlocal sent_foreign
        # Only send what's new since last emit
        if len(full_text) > len(sent_foreign):
            delta = full_text[len(sent_foreign):]
            sent_foreign = full_text
            await _emit(q, "assistant_delta", {"id": assistant_id, "channel": "foreign", "text": delta})

    last_debug_stage: Optional[str] = None
    assistant_end_sent = False  # ensure assistant_end is emitted once (at on_chain_end)

    async def pump():
        nonlocal last_debug_stage, json_buf, in_field, assistant_end_sent

        # Always start with thread id
        await _emit(q, "thread", {"thread_id": config["configurable"]["thread_id"]})

        try:
            async for ev in graph.astream_events(state, config=config, version="v2"):
                name = ev.get("event") or ev.get("name")
                meta = ev.get("metadata") or {}
                node = meta.get("langgraph_node")

                # INITIAL GREETING PATH (generate_initial_question)
                if name == "on_chain_end" and node == "generate_initial_question":
                    out = ev["data"]["output"]
                    try:
                        ai = out["messages"][0]
                        await _emit(q, "initial_message", {
                            "content": ai.content,
                            "translation": ai.additional_kwargs.get("translation"),
                            "audio_url": ai.additional_kwargs.get("audio_url"),
                        })
                    except Exception:
                        pass
                    continue

                # CALL_MODEL streaming lifecycle
                if node == "call_model":
                    if name == "on_chat_model_start":
                        await _emit(q, "assistant_start", {"id": assistant_id, "node": node})
                        # We'll stream foreign deltas below.

                    elif name == "on_chat_model_stream":
                        # The model is streaming STRUCTURED OUTPUT as JSON chunks.
                        # We only track the foreign field and emit deltas for it.
                        chunk = ev["data"]["chunk"]
                        text = getattr(chunk, "content", "") or ""
                        if not text:
                            continue

                        # Append incoming chunk
                        json_buf += text

                        # Detect if we are entering the foreign field
                        if in_field is None and f"\"{FIELD_FOREIGN}\":\"" in json_buf:
                            in_field = "foreign"
                            # Trim buffer up to the first quote after the key
                            json_buf = json_buf.split(f"\"{FIELD_FOREIGN}\":\"", 1)[1]

                        # If in foreign field, emit content until an unescaped closing quote
                        if in_field == "foreign":
                            i = 0
                            out_str = []
                            esc = False
                            while i < len(json_buf):
                                ch = json_buf[i]
                                if esc:
                                    # Minimal unescape handling for display
                                    if ch == 'n':
                                        out_str.append('\n')
                                    elif ch == 'r':
                                        out_str.append('\r')
                                    elif ch == 't':
                                        out_str.append('\t')
                                    elif ch in ['"', '\\']:
                                        out_str.append(ch)
                                    else:
                                        out_str.append(ch)
                                    esc = False
                                else:
                                    if ch == '\\':
                                        esc = True
                                    elif ch == '"':
                                        # Field finished; emit collected, switch out of field and keep remainder
                                        await _push_delta_foreign(''.join(out_str))
                                        json_buf = json_buf[i+1:]  # remainder after the closing quote
                                        in_field = None
                                        break
                                    else:
                                        out_str.append(ch)
                                i += 1
                            else:
                                # No terminator yet; emit incremental
                                if out_str:
                                    await _push_delta_foreign(sent_foreign + ''.join(out_str))
                                # Clear the consumed buffer
                                json_buf = ""

                    elif name == "on_chat_model_end":
                        # Do NOT emit assistant_end here (we'll emit once at on_chain_end to include audio_url)
                        pass

                    elif name == "on_chain_end" and not assistant_end_sent:
                        # The node returns the final AIMessage including audio_url + translation in additional_kwargs.
                        out = ev["data"]["output"]
                        try:
                            ai = out["messages"][0]
                            await _emit(q, "assistant_end", {
                                "id": assistant_id,
                                "ai_message": ai.content,  # final foreign text
                                "translation": ai.additional_kwargs.get("translation"),  # included once at the end
                                "audio_url": ai.additional_kwargs.get("audio_url"),
                            })
                            assistant_end_sent = True
                        except Exception:
                            pass

                # CORRECTIONS lane (rolled up as a single event)
                if name == "on_chain_end" and node == "correct_response":
                    out = ev["data"]["output"]

                    # Only proceed when it's the final dict shape from the node
                    if not isinstance(out, dict) or "corrections" not in out:
                        continue

                    corr = out["corrections"] or {}
                    for target_id, payload in corr.items():
                        corrected_message = ""
                        translation = ""
                        audio_url = None
                        corrected = False
                        if isinstance(payload, dict):
                            corrected_message = payload.get("corrected_message") or ""
                            translation = payload.get("translation") or ""
                            audio_url = payload.get("audio_url")
                            corrected = bool(payload.get("corrected"))

                        await _emit(q, "correction", {
                            "target_id": target_id,
                            "corrected_message": corrected_message,
                            "translation": translation,
                            "audio_url": audio_url,
                            "corrected": corrected,
                        })

            await _emit(q, "done", {"ok": True})
        except Exception as e:
            await _emit(q, "error", {"type": type(e).__name__, "message": str(e) or "Unknown error"})
        finally:
            await q.put("")  # sentinel to close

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

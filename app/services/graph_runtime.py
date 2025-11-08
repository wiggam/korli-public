# app/services/graph_runtime.py
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
from app.features.chat.graph import create_chat_graph


@asynccontextmanager
async def graph_runtime(database_url: str | None = None, langfuse_handler: LangfuseCallbackHandler | None = None) -> AsyncIterator:
    """
    Async context manager that:
      1) Opens an AsyncPostgresSaver from a connection string
      2) Calls .setup() (idempotent) to ensure tables exist
      3) Attaches the checkpointer to the workflow and compiles with Langfuse callbacks
      4) Yields the ready-to-use embedded graph
      5) Cleans up the checkpointer on shutdown

    Args:
        database_url: PostgreSQL connection string
        langfuse_handler: Langfuse callback handler (initialized at app startup)

    Usage:
        async with graph_runtime(db_url, langfuse_handler) as graph:
            await graph.ainvoke(...)

    Notes:
      - Langfuse callback handler is passed from app startup (app.state)
      - Compiles workflow with checkpointer and configures callbacks
    """
    dsn = database_url or os.getenv("DATABASE_URL")
    if not dsn:
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    saver_cm = AsyncPostgresSaver.from_conn_string(dsn)
    checkpointer = await saver_cm.__aenter__()
    try:
        await checkpointer.setup()
        
        # Create the workflow (done at runtime, not import time)
        chat_workflow = create_chat_graph()
        
        # Compile workflow with checkpointer, then add callbacks via config
        config = {"run_name": "k0rli-api-chat"}
        if langfuse_handler:
            config["callbacks"] = [langfuse_handler]
        
        embedded_graph = chat_workflow.compile(checkpointer=checkpointer).with_config(config)
        yield embedded_graph
    finally:
        # Ensure connections are closed cleanly on shutdown
        await saver_cm.__aexit__(None, None, None)

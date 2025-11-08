"""
LangGraph Studio Entry Point
==============================

This module provides a compiled graph specifically for LangGraph Studio (langgraph dev).
It is ISOLATED from the production FastAPI application to prevent any cross-contamination.

⚠️  DEVELOPMENT ONLY - DO NOT import this file in production code!

For production use via FastAPI, use app/main.py entry point instead.

Architecture:
-------------
- Uses MemorySaver (in-memory checkpointing)
- Lazily creates aiohttp sessions
- Auto-injects resources (Langfuse, sessions) into graph config
- Completely separate from FastAPI application lifecycle

Usage:
------
    langgraph dev

The studio will load this file and use the exported `chat_graph`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Add project root to Python path so we can import from app/
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

# Load environment variables first
load_dotenv()

import aiohttp
from langgraph.checkpoint.memory import MemorySaver
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler
lf_handler = LangfuseCallbackHandler()

from app.features.chat.graph import create_chat_graph
from app.services.http_utils import create_tcp_connector

# Initialize Langfuse if credentials are available
_langfuse_client = None
_langfuse_handler = None
try:
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        _langfuse_client = Langfuse()
        _langfuse_handler = LangfuseCallbackHandler()
        print("✓ Langfuse initialized for LangGraph Studio")
    else:
        print("⚠ Langfuse credentials not found - running without Langfuse tracking")
        # Create a basic Langfuse instance anyway (won't track but won't fail)
        _langfuse_client = Langfuse()
except Exception as e:
    print(f"⚠ Could not initialize Langfuse: {e}")
    _langfuse_client = Langfuse()


# Session factory for lazy initialization
# aiohttp sessions can only be created within an async context, so we create them
# on-demand when the graph is invoked
_sessions_cache = {}

def _get_or_create_session(session_type: str) -> aiohttp.ClientSession:
    """Lazily create and cache aiohttp sessions."""
    if session_type not in _sessions_cache:
        connector = create_tcp_connector()
        _sessions_cache[session_type] = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=30)
        )
    return _sessions_cache[session_type]


# Create a wrapper that injects sessions at runtime
class StudioGraphWrapper:
    """
    Wrapper that provides default config for LangGraph Studio.
    
    This wrapper automatically injects required resources (Langfuse client,
    aiohttp sessions) into the graph config, making it "just work" in Studio
    without needing to manually configure these dependencies.
    """
    
    def __init__(self, base_graph):
        self._base_graph = base_graph
        self._workflow = create_chat_graph()
        self._checkpointer = MemorySaver()
    
    def __getattr__(self, name):
        """Delegate all other attributes to the base graph."""
        return getattr(self._base_graph, name)
    
    async def ainvoke(self, input_data, config=None, **kwargs):
        """Inject default resources into config before invoking."""
        config = config or {}
        
        # Ensure configurable dict exists
        if "configurable" not in config:
            config["configurable"] = {}
        
        # Inject default resources if not provided
        if "langfuse_client" not in config["configurable"]:
            config["configurable"]["langfuse_client"] = _langfuse_client
        if "openai_session" not in config["configurable"]:
            config["configurable"]["openai_session"] = _get_or_create_session("openai")
        if "supabase_session" not in config["configurable"]:
            config["configurable"]["supabase_session"] = _get_or_create_session("supabase")
        
        return await self._base_graph.ainvoke(input_data, config, **kwargs)
    
    async def astream(self, input_data, config=None, **kwargs):
        """Inject default resources into config before streaming."""
        config = config or {}
        
        # Ensure configurable dict exists
        if "configurable" not in config:
            config["configurable"] = {}
        
        # Inject default resources if not provided
        if "langfuse_client" not in config["configurable"]:
            config["configurable"]["langfuse_client"] = _langfuse_client
        if "openai_session" not in config["configurable"]:
            config["configurable"]["openai_session"] = _get_or_create_session("openai")
        if "supabase_session" not in config["configurable"]:
            config["configurable"]["supabase_session"] = _get_or_create_session("supabase")
        
        async for chunk in self._base_graph.astream(input_data, config, **kwargs):
            yield chunk


# Create the workflow
chat_workflow = create_chat_graph()

# Create compiled version with callbacks for LangGraph Studio (langgraph dev)
chat_graph = chat_workflow.compile().with_config({"callbacks": [lf_handler], 'run_name': 'k0rli-dev-chat'})

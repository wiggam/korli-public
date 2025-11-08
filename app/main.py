# app/main.py
from __future__ import annotations

# Load environment variables FIRST, before any other imports
from dotenv import load_dotenv
load_dotenv()

import os
from contextlib import asynccontextmanager

import aiohttp
from fastapi import FastAPI
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

from app.routes.chat_route import router as chat_router
from app.services.graph_runtime import graph_runtime
from app.services.startup import validate_required_env_vars, print_startup_info
from app.services.http_utils import create_tcp_connector


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan (startup/shutdown) using an async context manager.
    
    Startup:
    - Validate environment variables
    - Initialize Langfuse client and callback handler
    - Create aiohttp sessions for OpenAI and Supabase
    - Build embedded graph with Postgres checkpointer
    
    Shutdown:
    - Close all aiohttp sessions
    - Close database connections
    """
    # Validate environment variables
    env_values = validate_required_env_vars()
    print_startup_info(env_values)
    
    # Initialize Langfuse client and callback handler
    langfuse_client = Langfuse()
    langfuse_handler = LangfuseCallbackHandler()
    
    # Create aiohttp sessions for external services
    openai_connector = create_tcp_connector()
    openai_session = aiohttp.ClientSession(
        connector=openai_connector,
        timeout=aiohttp.ClientTimeout(total=30)
    )
    
    supabase_connector = create_tcp_connector()
    supabase_session = aiohttp.ClientSession(
        connector=supabase_connector,
        timeout=aiohttp.ClientTimeout(total=30)
    )
    
    # Store resources in app.state for access by routes and services
    app.state.langfuse_client = langfuse_client
    app.state.langfuse_handler = langfuse_handler
    app.state.openai_session = openai_session
    app.state.supabase_session = supabase_session
    
    # Build embedded graph with checkpointer and callback handler
    db_uri = env_values["DATABASE_URL"]
    async with graph_runtime(db_uri, langfuse_handler) as graph:
        app.state.graph = graph
        yield
        
    # Cleanup: close aiohttp sessions
    await openai_session.close()
    await supabase_session.close()
    print("\n✓ Cleanup complete - all sessions closed\n")


app = FastAPI(
    title="Korli Language Learning API",
    description="AI-powered language learning assistant",
    version="1.0.0",
    lifespan=lifespan,
)

# Mount routers
app.include_router(chat_router, prefix="/api", tags=["chat"])


@app.get("/")
async def root():
    return {"message": "Welcome to Korli Language Learning API"}


@app.get("/health")
async def health():
    # optionally verify DB/graph here if you want a deeper healthcheck
    return {"status": "healthy"}

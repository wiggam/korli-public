# app/main.py
from __future__ import annotations

# Load environment variables FIRST, before any other imports
from dotenv import load_dotenv
load_dotenv()

import os
import time
import json
from contextlib import asynccontextmanager
from typing import Callable

import aiohttp
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler as LangfuseCallbackHandler

from app.routes.chat_route import router as chat_router
from app.services.graph_runtime import graph_runtime
from app.services.startup import validate_required_env_vars, log_startup_info
from app.services.http_utils import create_tcp_connector
from app.services.logging_config import setup_logging, get_logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan (startup/shutdown) using an async context manager.
    
    Startup:
    - Initialize logging
    - Validate environment variables
    - Initialize Langfuse client and callback handler
    - Create aiohttp sessions for OpenAI and Supabase
    - Build embedded graph with Postgres checkpointer
    
    Shutdown:
    - Close all aiohttp sessions
    - Close database connections
    """
    logger = get_logger(__name__)
    
    # Initialize logging first
    setup_logging()
    logger.info("Starting Korli API application")
    
    # Validate environment variables
    env_values = validate_required_env_vars()
    log_startup_info(env_values)
    
    # Initialize Langfuse client and callback handler
    langfuse_client = Langfuse()
    langfuse_handler = LangfuseCallbackHandler()
    logger.info("Langfuse client initialized")
    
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
    logger.info("HTTP sessions created for OpenAI and Supabase")
    
    # Store resources in app.state for access by routes and services
    app.state.langfuse_client = langfuse_client
    app.state.langfuse_handler = langfuse_handler
    app.state.openai_session = openai_session
    app.state.supabase_session = supabase_session
    
    # Build embedded graph with checkpointer
    # NOTE: Langfuse callbacks are added per-request in chat_route.py
    db_uri = env_values["DATABASE_URL"]
    async with graph_runtime(db_uri) as graph:
        app.state.graph = graph
        logger.info("Application startup complete")
        yield
        
    # Cleanup: close aiohttp sessions
    await openai_session.close()
    await supabase_session.close()
    logger.info("Cleanup complete - all sessions closed")


app = FastAPI(
    title="Korli Language Learning API",
    description="AI-powered language learning assistant",
    version="1.0.0",
    lifespan=lifespan,
)

# Request/Response logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next: Callable) -> Response:
    """Log all incoming requests and responses with context."""
    logger = get_logger(__name__)
    start_time = time.time()
    
    # Extract request body for context fields (only for POST requests to chat endpoints)
    # Note: We avoid reading body for streaming responses as it breaks the stream.
    # Context fields will be logged from the route handler instead for streaming requests.
    context_fields = {}
    
    # Only attempt to read body for non-streaming chat endpoints
    # For streaming requests, the route handler will log context separately
    if request.method == "POST" and "/api/chat/text" in str(request.url.path):
        # Skip body reading for streaming requests - let route handler log context
        # We can't determine if it's streaming without reading body, so we skip it entirely
        # and rely on route-level logging
        pass
    elif request.method == "POST" and "/api/chat" in str(request.url.path):
        # For other chat endpoints (non-streaming), try to read body
        try:
            body = await request.body()
            if body:
                body_data = json.loads(body)
                if "thread_id" in body_data:
                    context_fields["thread_id"] = body_data["thread_id"]
                if "foreign_language" in body_data:
                    context_fields["foreign_language"] = body_data["foreign_language"]
                if "native_language" in body_data:
                    context_fields["native_language"] = body_data["native_language"]
                if "student_level" in body_data:
                    context_fields["student_level"] = body_data["student_level"]
            
            # Recreate request with body for downstream handlers
            # Use a wrapper that properly handles the receive function
            original_receive = request._receive
            body_sent = False
            
            async def receive():
                nonlocal body_sent
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                # For subsequent calls (like disconnect messages), use original receive
                return await original_receive()
            
            request._receive = receive
        except (json.JSONDecodeError, Exception) as e:
            # If body parsing fails, continue without context fields
            logger.debug(f"Could not parse request body for logging: {e}")
            pass
    
    # Process request
    response = await call_next(request)
    
    # Calculate duration
    duration_ms = int((time.time() - start_time) * 1000)
    
    # Log request/response
    log_record = {
        "method": request.method,
        "path": str(request.url.path),
        "status_code": response.status_code,
        "duration_ms": duration_ms,
        **context_fields,
    }
    
    logger.info(
        f"{request.method} {request.url.path} - {response.status_code}",
        extra=log_record
    )
    
    return response

# Configure CORS
# Get allowed origins from environment variable or use defaults
cors_origins_env = os.getenv("CORS_ORIGINS", "")
if cors_origins_env:
    # Split comma-separated list from environment variable
    allowed_origins = [origin.strip() for origin in cors_origins_env.split(",")]
else:
    # Default origins for local development and production
    allowed_origins = [
        "http://localhost:3000",  # React/Next.js default
        "http://localhost:5173",  # Vite default
        "http://localhost:4200",  # Angular default
        "http://localhost:8080",  # Vue default
        "http://localhost:5174",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:4200",
        "http://127.0.0.1:8080",
        "https://korli-fe.vercel.app", # FE Url
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"^https://korli-[a-zA-Z0-9\-]+-voxor\.vercel\.app$",
    allow_credentials=True,
    allow_methods=["*"],  # Allow all HTTP methods (GET, POST, etc.)
    allow_headers=["*"],  # Allow all headers
)

# Mount routers
app.include_router(chat_router, prefix="/api", tags=["chat"])


@app.get("/")
async def root():
    return {"message": "Welcome to Korli Language Learning API"}


@app.get("/health")
async def health():
    """
    Health check endpoint.
    
    Returns 200 if the application is running.
    This endpoint can be used by load balancers and monitoring systems.
    """
    return {
        "status": "healthy",
    }

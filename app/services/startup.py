"""
Startup validation and initialization utilities.

This module provides functions to validate environment variables and
initialize external service connections during FastAPI startup.
"""

import os
from typing import Dict, List, Optional
from app.services.logging_config import get_logger


def validate_required_env_vars() -> Dict[str, str]:
    """
    Validate that all required environment variables are set.
    
    Returns:
        Dict of validated environment variables
        
    Raises:
        RuntimeError if any required variables are missing
    """
    required_vars = [
        "DATABASE_URL",
        "OPENAI_API_KEY",
        "SUPABASE_URL",
        "SUPABASE_KEY",
        "STRONG_MODEL",
        "FAST_MODEL",
    ]
    
    missing_vars: List[str] = []
    env_values: Dict[str, str] = {}
    
    for var in required_vars:
        value = os.getenv(var)
        if not value:
            missing_vars.append(var)
        else:
            env_values[var] = value
    
    if missing_vars:
        raise RuntimeError(
            f"Missing required environment variables: {', '.join(missing_vars)}. "
            f"Please check your .env file."
        )
    
    return env_values


def validate_optional_env_vars() -> Dict[str, Optional[str]]:
    """
    Get optional environment variables with defaults.
    
    Returns:
        Dict of optional environment variables
    """
    optional_vars = {
        "LANGFUSE_PUBLIC_KEY": os.getenv("LANGFUSE_PUBLIC_KEY"),
        "LANGFUSE_SECRET_KEY": os.getenv("LANGFUSE_SECRET_KEY"),
        "LANGFUSE_HOST": os.getenv("LANGFUSE_HOST"),
    }
    
    return optional_vars


def log_startup_info(env_values: Dict[str, str]) -> None:
    """
    Log startup information using structured logging.
    
    Args:
        env_values: Validated environment variables
    """
    logger = get_logger(__name__)
    
    logger.info("Korli API Startup - Validating configuration")
    logger.info(
        "Database connection configured",
        extra={"database_url_preview": env_values['DATABASE_URL'][:30] + "..."}
    )
    logger.info(
        "OpenAI API configuration",
        extra={"configured": bool(env_values.get('OPENAI_API_KEY'))}
    )
    logger.info(
        "Supabase configuration",
        extra={"configured": bool(env_values.get('SUPABASE_URL'))}
    )
    logger.info(
        "Model configuration",
        extra={
            "strong_model": env_values.get('STRONG_MODEL', 'Not set'),
            "fast_model": env_values.get('FAST_MODEL', 'Not set')
        }
    )
    
    # Check for Langfuse
    langfuse_configured = all([
        os.getenv("LANGFUSE_PUBLIC_KEY"),
        os.getenv("LANGFUSE_SECRET_KEY")
    ])
    logger.info(
        "Langfuse configuration",
        extra={"configured": langfuse_configured}
    )


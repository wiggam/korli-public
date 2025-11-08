"""
Startup validation and initialization utilities.

This module provides functions to validate environment variables and
initialize external service connections during FastAPI startup.
"""

import os
from typing import Dict, List, Optional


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


def print_startup_info(env_values: Dict[str, str]) -> None:
    """
    Print startup information for debugging.
    
    Args:
        env_values: Validated environment variables
    """
    print("\n" + "="*60)
    print("🚀 Korli API Startup")
    print("="*60)
    print(f"Database: {env_values['DATABASE_URL'][:30]}...")
    print(f"OpenAI API: {'✓ Configured' if env_values.get('OPENAI_API_KEY') else '✗ Missing'}")
    print(f"Supabase: {'✓ Configured' if env_values.get('SUPABASE_URL') else '✗ Missing'}")
    print(f"Strong Model: {env_values.get('STRONG_MODEL', 'Not set')}")
    print(f"Fast Model: {env_values.get('FAST_MODEL', 'Not set')}")
    
    # Check for Langfuse
    langfuse_configured = all([
        os.getenv("LANGFUSE_PUBLIC_KEY"),
        os.getenv("LANGFUSE_SECRET_KEY")
    ])
    print(f"Langfuse: {'✓ Configured' if langfuse_configured else '⚠ Not configured (optional)'}")
    print("="*60 + "\n")


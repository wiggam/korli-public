# app/features/prompts/langfuse_prompt.py
from __future__ import annotations

import os
from typing import Dict, Any, Optional, Union
from langfuse import Langfuse, observe

# Import local prompts
from app.features.prompts.chat.chat_system.system_chat_prompt import system_chat_prompt
from app.features.prompts.chat.initial_question.system_initial_greeting_prompt import system_initial_greeting_prompt
from app.features.prompts.chat.response_correction.system_response_correction import system_response_correction
from app.features.prompts.chat.response_correction.human_response_correction import human_response_correction
from app.features.prompts.chat.summary.human_summary_message import human_summary_message
from app.features.prompts.chat.summary.create_summary.system_summary_prompt import system_summary_prompt
from app.features.prompts.chat.summary.create_summary.human_summary_with_existing_prompt import human_summary_with_existing_prompt
from app.features.prompts.chat.summary.create_summary.human_summary_without_existing_prompt import human_summary_without_existing_prompt


class PromptWrapper:
    """Simple wrapper to mimic Langfuse prompt object structure with a .prompt attribute."""
    def __init__(self, prompt_text: str):
        self.prompt = prompt_text


class LocalPrompt:
    """
    Local prompt accessor that loads prompts from local Python files.
    Used for testing or when Langfuse is not available.
    
    Provides the same interface as LangfusePrompt.
    """
    def __init__(self):
        # Map prompt names to local prompt strings
        self._prompts: Dict[str, str] = {
            "chat_system/system_chat_prompt": system_chat_prompt,
            "initial_question/system_initial_greeting_prompt": system_initial_greeting_prompt,
            "response_correction/system_response_correction": system_response_correction,
            "response_correction/human_response_correction": human_response_correction,
            "summary/human_summary_message": human_summary_message,
            "summary/create_summary/system_summary_prompt": system_summary_prompt,
            "summary/create_summary/human_summary_with_existing_prompt": human_summary_with_existing_prompt,
            "summary/create_summary/human_summary_without_existing_prompt": human_summary_without_existing_prompt,
        }

    def get(self, prompt_name: str) -> PromptWrapper:
        """Get a prompt by name, returning a wrapper with .prompt attribute."""
        if prompt_name not in self._prompts:
            raise KeyError(f"Unknown prompt: {prompt_name}")
        return PromptWrapper(self._prompts[prompt_name])

    @property
    def system_chat_prompt(self):
        return self.get("chat_system/system_chat_prompt")

    @property
    def system_initial_greeting_prompt(self):
        return self.get("initial_question/system_initial_greeting_prompt")

    @property
    def system_response_correction(self):
        return self.get("response_correction/system_response_correction")

    @property
    def human_response_correction(self):
        return self.get("response_correction/human_response_correction")

    @property
    def human_summary_message(self):
        return self.get("summary/human_summary_message")

    @property
    def system_summary_prompt(self):
        return self.get("summary/create_summary/system_summary_prompt")

    @property
    def human_summary_with_existing_prompt(self):
        return self.get("summary/create_summary/human_summary_with_existing_prompt")

    @property
    def human_summary_without_existing_prompt(self):
        return self.get("summary/create_summary/human_summary_without_existing_prompt")


class LangfusePrompt:
    """
    Lazy, trace-visible prompt accessor.

    Key idea:
    - do NOT fetch prompts in __init__ (that runs outside request traces)
    - fetch when used inside nodes so it appears under the node span
    """
    def __init__(self, langfuse_client: Langfuse):
        self._client = langfuse_client
        self._cache: Dict[str, Any] = {}

    @observe(as_type="span", name="langfuse.get_prompt")
    def get(self, prompt_name: str):
        if prompt_name in self._cache:
            return self._cache[prompt_name]

        prompt = self._client.get_prompt(prompt_name)
        self._cache[prompt_name] = prompt
        return prompt

    @property
    def system_chat_prompt(self):
        return self.get("chat_system/system_chat_prompt")

    @property
    def system_initial_greeting_prompt(self):
        return self.get("initial_question/system_initial_greeting_prompt")

    @property
    def system_response_correction(self):
        return self.get("response_correction/system_response_correction")

    @property
    def human_response_correction(self):
        return self.get("response_correction/human_response_correction")

    @property
    def human_summary_message(self):
        return self.get("summary/human_summary_message")

    @property
    def system_summary_prompt(self):
        return self.get("summary/create_summary/system_summary_prompt")

    @property
    def human_summary_with_existing_prompt(self):
        return self.get("summary/create_summary/human_summary_with_existing_prompt")

    @property
    def human_summary_without_existing_prompt(self):
        return self.get("summary/create_summary/human_summary_without_existing_prompt")


def use_local_prompts() -> bool:
    """Check if local prompts should be used instead of Langfuse."""
    return os.getenv("USE_LOCAL_PROMPTS", "false").lower() in ("true", "1", "yes")


def get_prompt_provider(langfuse_client: Optional[Langfuse] = None) -> Union[LocalPrompt, LangfusePrompt]:
    """
    Factory function to get the appropriate prompt provider.
    
    Uses local prompts if USE_LOCAL_PROMPTS=true or if langfuse_client is None.
    """
    if use_local_prompts() or langfuse_client is None:
        return LocalPrompt()
    return LangfusePrompt(langfuse_client)

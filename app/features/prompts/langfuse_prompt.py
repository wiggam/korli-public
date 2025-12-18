# app/features/prompts/langfuse_prompt.py
from __future__ import annotations

import os
from typing import Dict, Any, Optional, Union
from langfuse import Langfuse, observe  # type: ignore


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

    @property
    def system_translation_prompt(self):
        return self.get("translation/system_translation_prompt")


def get_prompt_provider(langfuse_client: Langfuse) -> LangfusePrompt:
    """
    Factory function to get the prompt provider.
    
    Requires a valid Langfuse client.
    """
    if langfuse_client is None:
        raise ValueError("langfuse_client is required")
    return LangfusePrompt(langfuse_client)
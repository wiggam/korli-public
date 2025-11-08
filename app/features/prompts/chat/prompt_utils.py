
from typing import Tuple, List
from langchain_core.messages import BaseMessage
from langfuse import Langfuse

from app.features.prompts.level_information import level_information
from app.features.prompts.langfuse_prompt import LangfusePrompt


class ChatPromptHelper:
  def __init__(self, student_level: str, foreign_language: str, native_language: str, langfuse_client: Langfuse):
    # Load Langfuse prompts (leverages SDK's 60s cache for freshness)
    self.langfuse_prompts = LangfusePrompt(langfuse_client)

    # Variables (assume these are already validated by the calling code)
    self.student_level = student_level
    self.foreign_language = foreign_language
    self.native_language = native_language

    # Level Information    
    self.level_information = level_information[self.student_level]
    self.sentence_length = self.level_information["sentence_length"]
    self.level_description = self.level_information["level_description"]
    self.chat_guidelines = self.level_information["chat_guidelines"]
    self.student_level_requirements = self.create_student_level_requirements()
    self.sentence_number = self.level_information["sentence_number"]

    # Create the prompts
    self.system_prompt = self.create_system_prompt()
    self.human_initial_prompt = self.create_human_initial_prompt()
    self.system_correction_prompt = self.create_system_correction_prompt()
    

  def create_student_level_requirements(self) -> str:
    """Create formatted requirements string from chat guidelines"""
    requirements = ""
    for key, value in self.chat_guidelines.items():
      requirements += f"{key.upper()}: {value}\n"
    return requirements[:-2]

  def create_system_prompt(self) -> str:
    """Create the system prompt with all placeholders replaced"""
    return self.langfuse_prompts.system_chat_prompt.prompt.format(
      foreign_language=self.foreign_language,
      student_level=self.student_level,
      level_description=self.level_description,
      student_level_requirements=self.student_level_requirements,
      sentence_number=self.sentence_number,
      native_language=self.native_language
    )

  def create_human_initial_prompt(self) -> str:
    """Create the initial human prompt with all placeholders replaced"""
    return self.langfuse_prompts.human_initial_prompt.prompt.format(
      student_level=self.student_level,
      foreign_language=self.foreign_language,
      level_description=self.level_description,
      sentence_length=str(self.sentence_length),
      native_language=self.native_language
    )

  def create_summary_prompts(self, summary_length: int, messages_to_summarize: List[BaseMessage], existing_summary: str = "") -> Tuple[str, str]:
    """Create summary prompts with clear separation of old summary and new messages"""
    # Convert Messages to readable string format
    new_messages_text = self._format_messages_for_summary(messages_to_summarize)
    
    system_prompt = self.langfuse_prompts.system_summary_prompt.prompt.format(summary_length=summary_length)
    
    if existing_summary:
        # Use the prompt template for existing summaries
        human_prompt = self.langfuse_prompts.human_summary_with_existing_prompt.prompt.format(
          existing_summary=existing_summary,
          summary_length=summary_length,
          new_messages_text=new_messages_text
        )
    else:
        # Use the prompt template for new summaries
        human_prompt = self.langfuse_prompts.human_summary_without_existing_prompt.prompt.format(
          summary_length=summary_length,
          new_messages_text=new_messages_text
        )

    return (human_prompt, system_prompt)
  
  def _format_messages_for_summary(self, messages: List[BaseMessage]) -> str:
    """Convert LangChain Messages to a readable string format for summarization."""
    formatted_messages = []
    
    for message in messages:
      role = message.__class__.__name__.replace("Message", "").lower()
      content = message.content
      formatted_messages.append(f"{role.upper()}: {content}")
    
    return "\n".join(formatted_messages)

  def create_summary_message(self, summary: str, summary_length: int) -> str:
    """Create a summary message with placeholders replaced"""
    return self.langfuse_prompts.human_summary_message.prompt.format(
      summary_length=summary_length,
      summary=summary
    )

  def create_system_correction_prompt(self) -> str:
    """Create the system correction prompt with all placeholders replaced"""
    return self.langfuse_prompts.system_response_correction.prompt.format(
      foreign_language=self.foreign_language,
      native_language=self.native_language,
      student_level=self.student_level
    )

  def create_human_correction_prompt(self, message: BaseMessage) -> str:
    """Create the human correction prompt with all placeholders replaced"""
    return self.langfuse_prompts.human_response_correction.prompt.format(
      student_text=message.content,
      foreign_language=self.foreign_language,
      native_language=self.native_language,
      student_level=self.student_level
    )
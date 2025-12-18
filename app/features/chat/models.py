from pydantic import BaseModel, Field
from typing import List
from langchain_core.messages import BaseMessage

class LLMTurn(BaseModel):
    """Represents one tutor response with both languages:
    - foreign_language_message: message in the student's target language
    - native_language_message: translation in the student's native language
    """

    foreign_language_message: str = Field(
        ...,
        description="Your response in the student's target language"
    )
    native_language_message: str = Field(
        ...,
        description="The same message translated into the student's native language"
    )
    reasoning: str = Field(
        ...,
        description="Brief reasoning for the response in English (2-3 sentences max)"
    )


class LLMAskResponse(BaseModel):
    """Response to an ask mode question - can be in any language."""
    
    response: str = Field(
        ...,
        description="Your helpful response to the student's question, in whatever language is most appropriate"
    )
    reasoning: str = Field(
        ...,
        description="Brief reasoning for your response (2-3 sentences max)"
    )


class LLMSummary(BaseModel):
    """Summary of the conversation for context management"""
    summary: str

class LLMResponseCorrection(BaseModel):
    """Correction of the response of the student"""
    corrected_foreign_language: str = Field(..., description="The corrected message in the foreign language, or an empty string if the response was correct")
    native_language_message: str = Field(..., description="The corrected message in the native language")
    corrected: bool = Field(..., description="True if the response was corrected, False otherwise")


class LLMTranslation(BaseModel):
    """Translation of a message to the student's native language"""
    translation: str = Field(..., description="The translated text")
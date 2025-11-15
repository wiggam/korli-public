# app/interfaces/non_streaming_presenter.py
from typing import Dict, Any


def non_streaming_presenter(result: Dict[str, Any], thread_id: str):
  """
  Ideal Structure:
  {
    "thread_id": str,
    "ai_message": {
      "content": str,
      "translation": str,
      "audio_url": str,
    },
    "correction_message": {
      "content": str,
      "translation": str,
      "audio_url": str,
      "corrected": bool,
    }
  }
  """
  base_response = {
    "thread_id": thread_id,
    "ai_message": {
      "content": result["messages"][-1].content,
      "translation": result["messages"][-1].additional_kwargs.get("translation"),
      "audio_url": result["messages"][-1].additional_kwargs.get("audio_url"),
    }
  }
  try:
    last_human_message_id = result["messages"][-2].id
  except Exception:
    # First Turn  
    return base_response

  correction_data = result["corrections"].get(last_human_message_id, None)
  if correction_data and correction_data.get("corrected", False):
    base_response["correction_message"] = {
      "content": correction_data["corrected_message"],
      "translation": correction_data["translation"],
      "audio_url": correction_data["audio_url"],
      "corrected": correction_data["corrected"],
      }
  else:
    base_response["correction_message"] = {
      "corrected": False,
    }
  return base_response
from langfuse import Langfuse

class LangfusePrompt:
  """
  Wrapper for Langfuse prompts.
  
  Accepts a Langfuse client instance (initialized at app startup)
  and fetches all prompt templates from Langfuse.
  """
  def __init__(self, langfuse_client: Langfuse):
    # Chat Prompts
    self.test_prompt                           = langfuse_client.get_prompt("test_prompt")
    self.system_chat_prompt                    = langfuse_client.get_prompt("chat_system/system_chat_prompt")
    self.human_initial_prompt                  = langfuse_client.get_prompt("initial_question/human_initial_prompt")
    self.system_response_correction            = langfuse_client.get_prompt("response_correction/system_response_correction")
    self.human_response_correction             = langfuse_client.get_prompt("response_correction/human_response_correction")
    self.human_summary_message                 = langfuse_client.get_prompt("summary/human_summary_message")
    self.system_summary_prompt                 = langfuse_client.get_prompt("summary/create_summary/system_summary_prompt")
    self.human_summary_with_existing_prompt    = langfuse_client.get_prompt("summary/create_summary/human_summary_with_existing_prompt")
    self.human_summary_without_existing_prompt = langfuse_client.get_prompt("summary/create_summary/human_summary_without_existing_prompt")

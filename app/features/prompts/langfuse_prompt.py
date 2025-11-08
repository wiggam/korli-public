from langfuse import get_client
from dotenv import load_dotenv
load_dotenv()

# Initialize Langfuse client
langfuse = get_client()

class LangfusePrompt:
  def __init__(self):
    # Chat Prompts
    self.test_prompt                           = langfuse.get_prompt("test_prompt")
    self.system_chat_prompt                    = langfuse.get_prompt("chat_system/system_chat_prompt")
    self.human_initial_prompt                  = langfuse.get_prompt("initial_question/human_initial_prompt")
    self.system_response_correction            = langfuse.get_prompt("response_correction/system_response_correction")
    self.human_response_correction             = langfuse.get_prompt("response_correction/human_response_correction")
    self.human_summary_message                 = langfuse.get_prompt("summary/human_summary_message")
    self.system_summary_prompt                 = langfuse.get_prompt("summary/create_summary/system_summary_prompt")
    self.human_summary_with_existing_prompt    = langfuse.get_prompt("summary/create_summary/human_summary_with_existing_prompt")
    self.human_summary_without_existing_prompt = langfuse.get_prompt("summary/create_summary/human_summary_without_existing_prompt")

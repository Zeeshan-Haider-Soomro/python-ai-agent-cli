import os 
from dotenv import load_dotenv, find_dotenv

from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel, set_tracing_disabled

_:bool = load_dotenv(find_dotenv())

gemini_api_key = os.environ.get("GEMINI_API_KEY")
# print(f"Gemini API Key: {gemini_api_key}")

# Tracing disabled
set_tracing_disabled(disabled=True)

# 1. Which LLM Service?
external_client: AsyncOpenAI = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# 2. Which LLM Model?
llm_model: OpenAIChatCompletionsModel = OpenAIChatCompletionsModel(
    model="gemini-2.5-flash",
    openai_client=external_client
)


math_agent: Agent = Agent(name="General Knowledge Agent",
                     instructions="You are a helpful General knowledge assistant.",
                     model=llm_model) # gemini-2.5 as agent brain - chat completions

output = Runner.run_sync(starting_agent=math_agent, input="maine tum se phela sawal kia kiya ?")
print(f"Final Output: {output.final_output}")
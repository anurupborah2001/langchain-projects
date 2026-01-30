import os
from langchain import hub
from langchain.agents import AgentExecutor
from langchain.agents.react.agent import create_react_agent
from langchain_core.output_parsers.pydantic import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from prompt import REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS
from schema import AgentResponse

try:
  # load environment variables from .env file (requires `python-dotenv`)
  from dotenv import load_dotenv
  load_dotenv(override=True)
except ImportError:
    pass

tools = [TavilySearch()]

llm = ChatOpenAI(
  base_url="https://models.inference.ai.azure.com",
  api_key=os.getenv("GITHUB_TOKEN"),
  model_name="gpt-4o-mini",
  temperature=0
)
structured_llm = llm.with_structured_output(AgentResponse)
# react_prompt = hub.pull("hwchase17/react")

# output_paser = PydanticOutputParser(pydantic_object=AgentResponse)
# react_prompt_template_w_format_instructions = PromptTemplate(
#   template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
#   input_variables=["input", "agent_scratchpad", "tool_names"]  
# ).partial(format_instructions=output_paser.get_format_instructions())

react_prompt_template_w_format_instructions = PromptTemplate(
  template=REACT_PROMPT_WITH_FORMAT_INSTRUCTIONS,
  input_variables=["input", "agent_scratchpad", "tool_names"]  
).partial(format_instructions="")

react_agent = create_react_agent(
  llm=llm,
  tools=tools,
  prompt=react_prompt_template_w_format_instructions 
)
agent_executor = AgentExecutor(agent=react_agent, tools=tools, verbose=True)
extract_output = RunnableLambda(lambda x: x["output"])
chain = agent_executor | extract_output | structured_llm

def main():
  result = chain.invoke(
    input={
      "input": "search for 5 jobs posting for data enginner in Mumbai, India"
    }
  )
  print(result)
  
if __name__ == "__main__":
  main()

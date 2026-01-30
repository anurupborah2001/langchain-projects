import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_experimental.tools import PythonREPLTool
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0,
)

def code_interpreter():
  instructions =  """You are an agent designed to write and execute python code to answer questions.
  You have access to a python REPL, which you can use to execute python code.
  If you get an error, debug your code and try again.
  Only use the output of your code to answer the question. 
  You might know the answer without running any code, but you should still run the code to get the answer.
  If it does not seem like you can write code to answer the question, just return "I don't know" as the answer.
  """

  base_prompt = hub.pull("langchain-ai/react-agent-template")
  prompt = base_prompt.partial(instructions=instructions)
  tools = [PythonREPLTool()]
  agent = create_react_agent(
      prompt=prompt,
      llm=llm,
      tools=tools,
  )
  agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
  agent_executor.invoke(input={
    "input": "generate and save in current working directory 15 QRcodes that point to www.udemy.com/course/langchain, you have qrcode package installed already" 
  })
if __name__ == "__main__":
  code_interpreter()


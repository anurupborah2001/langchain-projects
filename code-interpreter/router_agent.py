import os
from typing import Any
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain import hub
from langchain_core.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain_experimental.tools import PythonREPLTool
from langchain_openai import ChatOpenAI
from langchain_experimental.tools import PythonREPLTool
from langchain_experimental.agents.agent_toolkits import create_csv_agent


llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0,
)

def router_agent():
  print("Start...")

  instructions = """You are an agent designed to write and execute python code to answer questions.
  You have access to a python REPL, which you can use to execute python code.
  You have qrcode package installed
  If you get an error, debug your code and try again.
  Only use the output of your code to answer the question. 
  You might know the answer without running any code, but you should still run the code to get the answer.
  If it does not seem like you can write code to answer the question, just return "I don't know" as the answer.
  """
  
  ### Code Interpreter Agent
  base_prompt = hub.pull("langchain-ai/react-agent-template")
  code_interpreter_prompt = base_prompt.partial(instructions=instructions)

  conde_interpreter_tools = [PythonREPLTool()]
  python_agent = create_react_agent(
      prompt=code_interpreter_prompt,
      llm=llm,
      tools=conde_interpreter_tools,
  )
  python_agent_executor = AgentExecutor(agent=python_agent, tools=conde_interpreter_tools, verbose=True)


  ###CSV Agent
  csv_agent_executor: AgentExecutor = create_csv_agent(
      llm=llm,
      path="movies.csv",
      verbose=True,
      allow_dangerous_code=True,
  )

  ##Router Agent
  def python_agent_executor_wrapper(original_prompt: str) -> dict[str, Any]:
        return python_agent_executor.invoke({"input": original_prompt})
  
  tools = [
    Tool(
      name="Python Agent",
      func=python_agent_executor_wrapper,
      description="""useful when you need to transform natural language to python and execute the python code,
      returning the results of the code execution
      DOES NOT ACCEPT CODE AS INPUT""",
    ),
     Tool(
      name="CSV Agent",
      func= csv_agent_executor.invoke,
      description="""useful when you need to answer question over movies.csv file,
      takes an input the entire question and returns the answer after running pandas calculations"""
    ),
  ]
  
  router_agent_prompt = base_prompt.partial(instructions="")
  router_agent = create_react_agent(
      prompt=router_agent_prompt,
      llm=llm,
      tools=tools,
  )
  router_agent_exec = AgentExecutor(agent=router_agent, tools=tools, verbose=True)
  print(
    router_agent_exec.invoke(
        {
            "input": "Which movie has the highest score percentage?",
        }
    )
  )
  print(
    router_agent_exec.invoke(
        {
            # "input": "Generate and save in current working directory 15 qrcodes that point to `www.udemy.com/course/langchain`",
            "input": "Write a python method to add two numbers.",
        }
    )
  )
if __name__ == "__main__":
  router_agent()
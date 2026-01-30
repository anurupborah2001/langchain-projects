import os

try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv(override=True)
except ImportError:
    pass
from langchain_experimental.tools import PythonREPLTool
from langchain_experimental.agents.agent_toolkits import create_csv_agent
from langchain_openai import ChatOpenAI
from langchain.agents.agent_types import AgentType
from langchain import hub

llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0,
)

instructions = """You are an agent designed to write and execute python code to answer questions.
  You have access to a python REPL, which you can use to execute python code.
  If you get an error, debug your code and try again.
  Only use the output of your code to answer the question. 
  You might know the answer without running any code, but you should still run the code to get the answer.
  If it does not seem like you can write code to answer the question, just return "I don't know" as the answer.
"""
base_prompt = hub.pull("langchain-ai/react-agent-template")
prompt = base_prompt.partial(instructions=instructions)

def csv_agent():
    csv_agent = create_csv_agent(llm=llm, path="movies.csv", verbose=True, allow_dangerous_code=True, prompt=prompt, agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION)
    csv_agent.invoke(input={"input": "In the movies.csv file , how many are the movies with genre `Comedy`?"})

if __name__ == "__main__":
    csv_agent()

import os
from typing import Union
from langchain.prompts.prompt import PromptTemplate
from langchain.tools import tool, Tool
from langchain.tools.render import render_text_description
from langchain_openai import ChatOpenAI
from langchain.agents.output_parsers.react_single_input import (
    ReActSingleInputOutputParser,
)
from langchain_core.agents import AgentAction, AgentFinish
from langchain.agents.format_scratchpad.log import format_log_to_str
from callback import AgentCallabackHandler

try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv(override=True)
except ImportError:
    pass


def find_tool_by_name(tools: list[Tool], tool_name: str):
    for tool in tools:
        if tool.name == tool_name:
            return tool
    return ValueError(f"The tool with name {tool_name} not found.")


@tool
def get_text_length(text: str):
    """
    Return the length of the string
    """
    text = text.strip("'\n").strip(
        '"'
    )  # stripping away non alphabetic characters just in case
    return len(text)


if __name__ == "__main__":
    # print(get_text_length.invoke(input={"text": "Anurup"}))
    tools = [get_text_length]
    
    #https://smith.langchain.com/hub/gitmaxd/react-agent?organizationId=5075780e-45c5-41c4-8ca7-e9291d6abbfc
    agent_template = """
  Answer the following questions as best you can. You have access to the following tools:

  {tools}

  Use the following format:

  Question: the input question you must answer
  Thought: you should always think about what to do
  Action: the action to take, should be one of [{tool_names}]
  Action Input: the input to the action
  Observation: the result of the action
  ... (this Thought/Action/Action Input/Observation can repeat N times)
  Thought: I now know the final answer
  Final Answer: the final answer to the original input question

  Begin!

  Question: {input}
  Thought: {agent_scratchpad}
  """

    prompt_template = PromptTemplate.from_template(template=agent_template).partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools]),
    )

    llm = ChatOpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=os.getenv("GITHUB_TOKEN"),
        model_name="gpt-4o-mini",
        temperature=0,
        stop=["\nObservation", "Observation"],
        callbacks=[AgentCallabackHandler()],
    )
    intermediate_steps = []

    agent = (
      {
        "input": lambda x: x["input"],
        "agent_scratchpad": lambda x: format_log_to_str(x["agent_scratchpad"]),
      }
      | prompt_template
      | llm
      | ReActSingleInputOutputParser()
    )
    agent_step = ""

    while not isinstance(agent_step, AgentFinish):
        agent_step: Union[AgentAction, AgentFinish] = agent.invoke(
            {
                "input": "What is the length in character for text : DOG?",
                "agent_scratchpad": intermediate_steps,
            }
        )
        print(agent_step)

        if isinstance(agent_step, AgentAction):
            tool_name = agent_step.tool
            tool_input = agent_step.tool_input
            tool_to_use = find_tool_by_name(tools, tool_name)
            observation = tool_to_use.func(str(tool_input))
            print(f"Observation: {observation}")
            intermediate_steps.append((agent_step, observation))

    if isinstance(agent_step, AgentFinish):
        print(f"Agent return step: {agent_step.return_values}")

import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from tools.agent_tools import get_profile_url_travily

try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv(override=True)
except ImportError:
    pass
from langchain_openai import ChatOpenAI
from langchain.prompts.prompt import PromptTemplate
from langchain_core.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub


# https://python.langchain.com/v0.1/docs/modules/agents/agent_types/
# https://langchaincourse.notion.site/1a342623556380c4baa3daba95f6e34f?v=1a3426235563803cbca7000c39ebfa23
# https://github.com/emarco177/ice_breaker/blob/main/ice_breaker.py
def twitter_profile_look_up_agent(name: str) -> str:
    template = """
       given the name {name_of_person} I want you to find a link to their Twitter/ X profile page, and extract from it their username
       In Your Final answer only the person's username
       which is extracted from: https://x.com/USERNAME
  """
    llm = ChatOpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=os.getenv("GITHUB_TOKEN"),
        model_name="gpt-4o-mini",
        temperature=0,
    )
    prompt_template = PromptTemplate(
        input_variables=["name_of_person"], template=template
    )
    tools_for_agent = [
        Tool(
            name="Crawl Google for Twitter profile page",
            func=get_profile_url_travily,
            description="useful for when you need get the Twitter profile",
        ),
    ]

    react_prompt = hub.pull("hwchase17/react")
    react_agent = create_react_agent(
        llm=llm, tools=tools_for_agent, prompt=react_prompt
    )
    agent_executor = AgentExecutor(
        tools=tools_for_agent, agent=react_agent, verbose=True
    )
    result = agent_executor.invoke(
        input={"input": prompt_template.format_prompt(name_of_person=name)}
    )
    twitter_profile_name = result["output"]
    return twitter_profile_name


if __name__ == "__main__":
    name = "Harrison Chase"
    linekd_url = twitter_profile_look_up_agent(name)
    print(linekd_url)

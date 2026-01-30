import os
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentExecutor, AgentType
from main import get_text_length

llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0,
)

agent_executor: AgentExecutor = initialize_agent(
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    tools=[get_text_length],
    verbose=True,
)
agent_executor.invoke({"input": "What is the length of the text : DOG?"})

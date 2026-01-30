import os
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

from schema import AgentResponse

##Using create_agent to implement the agent which internally uses the Langgraph
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

# Define tools
tools = [TavilySearch()]

# Initialize the LLM
llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0
)

# Create agent with structured output using ToolStrategy
agent = create_agent(
    model=llm,
    tools=tools,
    response_format=ToolStrategy(AgentResponse),
    system_prompt="""You are a helpful assistant that searches for information and provides structured responses. 
    When searching for job postings or other information, provide comprehensive answers with relevant sources.
    Always include the URLs of sources you used in your response."""
)

def main():
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "search for 5 jobs posting for data engineer in Mumbai, India"}]}
    )
    
    # Extract the structured response
    structured_response = result["structured_response"]
    print("Answer:", structured_response.answer)
    print("Sources:")
    for source in structured_response.url:
        print(f"  - {source.url}")
    
    return structured_response

if __name__ == "__main__":
    main()

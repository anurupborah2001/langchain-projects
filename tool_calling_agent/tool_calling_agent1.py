import os
from dotenv import load_dotenv

load_dotenv()
from typing import List
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

# --- New/Correct V1 Imports for Agent Execution ---
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain import hub
from langchain_core.prompts import ChatPromptTemplate


tavily = TavilyClient()

class Source(BaseModel):
  """
  Schema for a source used by the agent
  """
  url:str = Field(description="The URL of the source")
  # Add title and content to make the source useful later
  title: str = Field(description="The title of the search result")
  content: str = Field(description="A snippet of the content from the source")
  
class AgentResponse(BaseModel):
  """
  Schema for agent response with answer and sources
  """
  answer:str = Field(description="The agent's answer to the query")
  sources: List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")
    

@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    print(f"-> Searching for: {query}")
    try:
        results = tavily.search(query=query, max_results=3)
        # Format the result into a simple string for the agent
        formatted_results = "\n".join([
            f"Source: {res['url']}\nContent: {res['content']}" 
            for res in results.get('results', [])
        ])
        return formatted_results if formatted_results else "No relevant search results found."
    except Exception as e:
        return f"An error occurred during search: {e}"


# --- Agent Setup ---
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0) # Switched to gpt-4o-mini as gpt-5 is often unavailable
llm = ChatOpenAI(
  base_url="https://models.inference.ai.azure.com", # Check this URL
  api_key=os.getenv("GITHUB_TOKEN"), # <-- **HIGHLY LIKELY INCORRECT KEY**
  model="gpt-4o-mini",
  temperature=0,
)
structured_llm = llm.with_structured_output(AgentResponse)
tools = [search]

# 1. Get the standard tool-calling prompt
# This prompt tells the LLM how to format its thoughts and tool actions.
prompt = hub.pull("hwchase17/openai-functions-agent") 

# 2. Create the Agent (the reasoning engine)
# This creates the Runnable that takes the prompt, LLM, and tools and produces the action.
agent_runnable = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# This handles the Thought->Action->Observation cycle.
agent_executor = AgentExecutor(
    agent=agent_runnable,
    tools=tools,
    verbose=True, # Recommended to keep this to debug the Thought/Action/Observation loop
)

response_formatter_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a formatter. Take the user's query and the answer provided by the agent. Extract the final answer and *only* the sources mentioned in the search observation (URL, Title, Content) into the required JSON format."),
    ("human", "Query: {query}\n\nAgent Answer:\n{answer}"),
])

final_structured_chain = (
    response_formatter_prompt 
    | structured_llm # Use the LLM that is forced to output AgentResponse schema
)

def main():
    print("Hello from langchain-course!")
    
    # Input is passed as a simple dictionary with the "input" key
    query_input = "search for 3 job postings for an ai engineer using langchain in the bay area on linkedin and list their details"
    
    # 1. Run the AgentExecutor to get the final answer string
    agent_result = agent_executor.invoke({"input": query_input})
    
    # 2. Run the final chain to format the result into the AgentResponse schema
    print("\n--- Formatting Final Output ---")
    final_response_object: AgentResponse = final_structured_chain.invoke({
        "query": query_input,
        "answer": agent_result["output"]
    })
    
    # --- Final Output ---
    print("\n--- Final Structured Output (Python Object) ---")
    print(f"Type: {type(final_response_object)}")
    print(f"Answer: {final_response_object.answer}")
    print("\nSources:")
    for source in final_response_object.sources:
        print(f"  - URL: {source.url}")
        print(f"    Title: {source.title}")
        print(f"    Content Snippet: {source.content[:50]}...")

if __name__ == "__main__":
    main()
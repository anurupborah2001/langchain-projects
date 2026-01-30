import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.tools import tool
from tavily import TavilyClient # Assuming you are using the official Tavily client, not the LangChain wrapper TavilySearch
import getpass

# --- Setup for Tavily and Environment Variables ---

# It's better practice to check and set keys (optional: use getpass for interactive setting)
if 'TAVILY_API_KEY' not in os.environ:
    print("Please set the TAVILY_API_KEY environment variable.")
    # If running interactively, you can uncomment the line below to set it:
    # os.environ["TAVILY_API_KEY"] = getpass.getpass("Tavily API Key:") 

# NOTE: The LLM setup uses os.getenv("GITHUB_TOKEN") as api_key. 
# This is usually incorrect for OpenAI or Azure OpenAI. It should be the OpenAI/Azure API key.
# Assuming you have the correct key set for the LLM configuration.
if 'OPENAI_API_KEY' not in os.environ:
    print("Please set the OPENAI_API_KEY (or relevant key for your LLM).")
    # os.environ["OPENAI_API_KEY"] = getpass.getpass("OpenAI API Key (or Azure key):")

# Initialize Tavily Client
# The TavilySearch class is a LangChain wrapper, but if you're using the base client, it's TavilyClient
# If you are using the older LangChain TavilySearch, ensure it's imported correctly: `from langchain_community.tools.tavily.tool import TavilySearchResults`
# For this example, we use the TavilyClient and wrap its search method.
tavily_client = TavilyClient() 

# --- Define Tools ---

@tool
def search(query: str) -> str: # Change return type hint to str for ReAct observation
    """Search the internet for up-to-date information on a given topic."""
    try:
        # Use TavilyClient's search method
        results = tavily_client.search(query=query, max_results=5)
        # Format results into a string for the ReAct observation
        formatted_results = "\n".join([f"Source: {res['url']}, Content: {res['content']}" for res in results.get('results', [])])
        return formatted_results if formatted_results else "No search results found."
    except Exception as e:
        return f"Error during search: {e}"

@tool
def multiply(x: float, y: float) -> float:
    """Multiply x and y."""
    return x * y

tools = [search, multiply]

# --- Correct Prompt Usage ---
# IMPORTANT: Use the official LangChain Hub ReAct prompt to ensure the correct format.
# This ensures that the agent correctly parses the Thought/Action/Action Input/Observation.
try:
    from langchain import hub
    # Pull the canonical ReAct prompt template
    prompt = hub.pull("hwchase17/react") 
except ImportError:
    # Fallback if langchain-cli is not installed (you should install it with: pip install langchain-cli)
    # The default prompt has the correct structure.
    print("Warning: Could not pull prompt from LangChain Hub. Using a basic ReAct template.")
    # A simplified but correct ReAct structure for the assistant message:
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant. Use the following tools to answer questions. You must always reason using the Thought/Action/Action Input/Observation format before giving a Final Answer.\n\nTools:\n{tools}\n\nTool Names:\n{tool_names}"),
        ("human", "{input}"),
        ("assistant", "{agent_scratchpad}"),
    ])


# --- Initialize LLM and Agent Executor ---

# IMPORTANT: Ensure your ChatOpenAI initialization is correct.
# If you are using Azure, the arguments should typically be:
# llm = ChatOpenAI(
#   openai_api_base=base_url, 
#   openai_api_key=api_key, 
#   deployment_name=model_name, # or azure_deployment 
#   model_name=model_name,
#   temperature=0,
# )
# Given your current setup, it is likely that the LLM is failing to connect 
# or authenticate, which would prevent it from generating any output.
llm = ChatOpenAI(
  base_url="https://models.inference.ai.azure.com", # Check this URL
  api_key=os.getenv("GITHUB_TOKEN"), # <-- **HIGHLY LIKELY INCORRECT KEY**
  model="gpt-4o-mini",
  temperature=0,
)

agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt, # Use the corrected prompt
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True, # Keep this to see the Thought/Action/Observation loop
    # Add handle_parsing_errors to gracefully manage model mistakes
    handle_parsing_errors=True, 
)

print("--- Agent Execution ---")

result = agent_executor.invoke({
    "input": "What is the weather in Dubai right now? Compare with San Francisco. Return in Celsius.",
})

print("--- Final Output ---")
print(result["output"])
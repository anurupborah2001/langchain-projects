from langchain_anthropic import ChatAnthropic
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults

memory = MemorySaver()
model = ChatAnthropic(model_name="claude-3-sonnet-20240229")
search = TavilySearchResults(max_results=2)
tools = [search]
react_agent = create_react_agent(model=model, tools=tools, checkpointer=memory)
config = {"configurable": {"thread_id": "test123"}}
for items in react_agent.stream(
    {"messages": [HumanMessage(content="I am Anurup. I live in Singapore")]},
    config,
    stream_mode="values",
):
    items["messages"][-1].pretty_print()

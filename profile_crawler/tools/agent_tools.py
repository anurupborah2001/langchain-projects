## https://tavily.com/
# Tavily has nice integration with langchain
# It not onky use Google or Bing, it takes the request and find out what is thebest way to use in Langchain, RAG,
# Saearch engine optimized for LLM, it has prebuild implemente d logic of taking questiona and find out the best answer that
# we are looking for that suits for LLM
from langchain_community.tools.tavily_search import TavilySearchResults


def get_profile_url_travily(name: str):
    search = TavilySearchResults()
    results = search.run(f"{name}")
    return results

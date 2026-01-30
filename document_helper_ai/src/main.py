import os
from typing import Any, Dict, List
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain_pinecone import PineconeVectorStore
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain_openai import OpenAIEmbeddings
from langchain import hub
from langchain_openai import ChatOpenAI
from langchain.chains.history_aware_retriever import create_history_aware_retriever

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


##Firecrawl is an application that scraps a website and convert them to digestable data to LLM application.
## Firecrawl: https://www.firecrawl.dev/
## Crawl4ai: https://github.com/unclecode/crawl4ai
## Reader Jina AI: https://jina.ai/reader/   Example: https://r.jina.ai/https://www.straitstimes.com/
## LLM Scraper : https://github.com/mishushakov/llm-scraper 
## ScrapeGraphAI: https://github.com/ScrapeGraphAI/Scrapegraph-ai
## Crawlee: https://crawlee.dev/
## https://dev.to/milasuperstar/top-open-source-ai-web-scrapers-to-fire-up-your-market-research-161m


#https://chat.langchain.com/
# https://github.com/langchain-ai/chat-langchain
#Promppts: https://github.com/langchain-ai/chat-langchain/blob/master/backend/retrieval_graph/prompts.py
llm = ChatOpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=os.getenv("GITHUB_TOKEN"),
    model_name="gpt-4o-mini",
    temperature=0,
)


def run_llm(query: str, chat_history: List[Dict[str, Any]] = []):
  vector_database = PineconeVectorStore(index_name=os.environ["PINECONE_INDEX"],embedding=embeddings)
  ## Retrieval QA Chat Prompt
  retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
  ## Rephrase Prompt
  rephrase_prompt =  hub.pull("langchain-ai/chat-langchain-rephrase")
  combine_docs_chain = create_stuff_documents_chain(llm, retrieval_qa_chat_prompt)
  history_aware_retriever = create_history_aware_retriever(
    llm=llm,
    retriever=vector_database.as_retriever(),
    prompt=rephrase_prompt
  )
  retrieve_chain = create_retrieval_chain(retriever=history_aware_retriever,combine_docs_chain=combine_docs_chain)
  result_agent = retrieve_chain.invoke(input={"input": query, "chat_history": chat_history})
  result = {
    "query": result_agent["input"],
    "result": result_agent["answer"],
    "source_documents": result_agent["context"],
  }
  return result

if __name__ == "__main__":
  res = run_llm(query="What is Langchain chain?")
  print(res["result"])
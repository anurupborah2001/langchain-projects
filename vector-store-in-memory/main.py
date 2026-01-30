##pip install langchain-openai
##pip install langchain-community
##pip install langchainhub
##pip install faiss-cpu
import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain

if __name__ == "__main__":
  print("Read PDF using in memory FAISS Vector DB")
  
  llm = ChatOpenAI(
      base_url="https://models.inference.ai.azure.com",
      api_key=os.getenv("GITHUB_TOKEN"),
      model_name="gpt-4o-mini",
      temperature=0,
  )
  
  model_name = "sentence-transformers/all-MiniLM-L6-v2"
  embeddings = HuggingFaceEmbeddings(model_name=model_name)
  
  faiss_vectorestore_read = FAISS.load_local("faiss_transformer",embeddings,allow_dangerous_deserialization=True)
  retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
  combine_docs_chain = create_stuff_documents_chain(llm,retrieval_qa_chat_prompt)
  retrieve_chain = create_retrieval_chain(retriever=faiss_vectorestore_read.as_retriever(),combine_docs_chain=combine_docs_chain)
  result_agent = retrieve_chain.invoke(input={"input": "Provide the Gist about the transformer model in a paragraph of 5 lines"})
  print(result_agent["answer"])

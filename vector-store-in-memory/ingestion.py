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
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS

if __name__ == "__main__":
  print("Save PDF using in memory FAISS Vector DB")
  
  current_directory = os.getcwd()
  pdf_loader = PyPDFLoader(file_path=f"{current_directory}/vector-store-in-memory/TransformerPaper.pdf")
  documents = pdf_loader.load()
  
  print("Splitting the document.....")
  text_splitting = CharacterTextSplitter(chunk_size=1000, chunk_overlap=30, separator="\n")
  docs = text_splitting.split_documents(documents)
  print(f"Created {len(docs)} chunks.")

  llm = ChatOpenAI(
      base_url="https://models.inference.ai.azure.com",
      api_key=os.getenv("GITHUB_TOKEN"),
      model_name="gpt-4o-mini",
      temperature=0,
  )
  
  model_name = "sentence-transformers/all-MiniLM-L6-v2"
  embeddings = HuggingFaceEmbeddings(model_name=model_name)

  faiss_vector_db = FAISS.from_documents(docs,embeddings)
  faiss_vector_db.save_local("faiss_transformer")
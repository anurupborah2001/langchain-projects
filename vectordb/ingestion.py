
import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain_community.document_loaders import TextLoader
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings


if __name__ == "__main__":
  current_directory = os.getcwd()
  
  print("Loading the document.....")
  text_loader = TextLoader(f"{current_directory}/vectordb/mediumblog.txt")
  document = text_loader.load()
  
  # Text Splittin
  print("Splitting the document.....")
  text_splitting = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
  texts = text_splitting.split_documents(document)
  print(f"Created {len(texts)} chunks.")
  
# ✅ Set up embedding model (choose any HF-supported model)
# model_name = "sentence-transformers/all-MiniLM-L6-v2"
# embeddings = HuggingFaceEmbeddings(model_name=model_name)
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en",
    model_kwargs={"device": "cpu"}  # or "cuda" if using GPU
)
PineconeVectorStore.from_documents(documents=texts,embedding=embeddings,index_name=os.environ["PINECONE_INDEX"])
print("finish ingestion.....")
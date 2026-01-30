import os
from tqdm import tqdm
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import ReadTheDocsLoader
# from azure_embedding import AzureInferenceEmbedding
# from langchain_openai import OpenAIEmbeddings
# import tiktoken
# from langchain.embeddings.base import Embeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
# from langchain_ollama import OllamaEmbeddings

endpoint = "https://models.inference.ai.azure.com"
model_name = "text-embedding-3-small"
token = os.environ["GITHUB_TOKEN"]

# embedding = AzureInferenceEmbedding(endpoint, token, model_name)
# embedding = OpenAIEmbeddings(openai_api_key=os.environ.get("OPENAI_API_KEY"),model="text-embedding-3-small")
# embedding = OllamaEmbeddings(model="nomic-embed-text")
# embedding = HuggingFaceEmbeddings(model_name="intfloat/e5-large-v2")

# embedding = HuggingFaceEmbeddings(
#     model_name="BAAI/bge-large-en",
#     model_kwargs={"device": "cpu"}  # or "cuda" if using GPU
# )

def ingestion():
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    ## Load the document
    document_loader = ReadTheDocsLoader(path="langchain-docs/langchain.readthedocs.io/en/latest")
    documents = document_loader.load()
    print(f"loaded {len(documents)} documents")
    
    ## Splitting the document into chunks
    # RecursiveCharacterTextSplitter
    # Smart/flexible splitter that uses a list of separators in order of priority.
    # It tries to split with the most meaningful separator first (e.g., \n\n, \n, .), then falls back to smaller ones ( , "") if needed.
    # Helps prevent chunks from being too large, while preserving semantic structure as much as possible.
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=50)
    documents_split = text_splitter.split_documents(documents)
    for doc in documents_split:
      new_url = doc.metadata["source"]
      new_url = new_url.replace("langchain-docs", "https://")
      doc.metadata.update({"source": new_url})
    print(f"Number of chunks to ingest: {len(documents_split)}")
    
    # batch_embeddings(documents_split,embedding)
    #Adding the documents to PineconeVectorDB
    # PineconeVectorStore.from_documents(documents_split, embeddings, index_name=os.environ["PINECONE_INDEX"])
    
    batch_size = 10
    for i in tqdm(range(0, len(documents_split), batch_size), desc="Ingesting"):
      batch_docs = documents_split[i:i + batch_size]
      try:
          PineconeVectorStore.from_documents(
              documents=batch_docs,
              embedding=embeddings,
              index_name=os.environ["PINECONE_INDEX"]
          )
      except Exception as e:
          print(f"Error on batch {i}-{i+batch_size}: {e}")
            
if __name__ == "__main__":
  ingestion() 

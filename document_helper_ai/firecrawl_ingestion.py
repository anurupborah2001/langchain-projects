import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass
from langchain_community.document_loaders import FireCrawlLoader
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from firecrawl import ScrapeOptions

def build_vector_retriever(firecrawl_api_key, scrape_url):
    try:
        loader = FireCrawlLoader(api_key=firecrawl_api_key, url=scrape_url, mode="scrape")
        documents = loader.load()
        
        # Initialize Pinecone vector store
        vectorstore = PineconeVectorStore.from_documents(
            documents=documents,
            embedding=OpenAIEmbeddings(),
            index_name=os.environ["PINECONE_INDEX"],
            api_key=os.environ["PINECONE_API_KEY"]
        )
        
        return vectorstore.as_retriever()
    except Exception as e:
        print(f"Error in build_vector_retriever: {str(e)}")
        raise

def firecrawl_ingestion():
    try:
        langchain_documents_base_urls = [
            "https://python.langchain.com/docs/integrations/chat/",
            # "https://python.langchain.com/docs/integrations/llms/",
            # "https://python.langchain.com/docs/integrations/text_embedding/",
            # "https://python.langchain.com/docs/integrations/document_loaders/",
            # "https://python.langchain.com/docs/integrations/document_transformers/",
            # "https://python.langchain.com/docs/integrations/vectorstores/",
            # "https://python.langchain.com/docs/integrations/retrievers/",
            # "https://python.langchain.com/docs/integrations/tools/",
            # "https://python.langchain.com/docs/integrations/stores/",
            # "https://python.langchain.com/docs/integrations/llm_caching/",
            # "https://python.langchain.com/docs/integrations/graphs/",
            # "https://python.langchain.com/docs/integrations/memory/",
            # "https://python.langchain.com/docs/integrations/callbacks/",
            # "https://python.langchain.com/docs/integrations/chat_loaders/",
            # "https://python.langchain.com/docs/concepts/",
        ]
        
        for url in langchain_documents_base_urls:
            print(f"Crawling page for URL: {url}")
            try:
                # Initialize FireCrawlLoader with basic parameters
                loader = FireCrawlLoader(
                    url=url,
                    mode="crawl",
                    api_key=os.environ["FIRECRAWL_API_KEY"]
                )

                docs = loader.load()

                # Initialize Pinecone vector store with proper API key
                PineconeVectorStore.from_documents(
                    documents=docs,
                    embedding=OpenAIEmbeddings(),
                    index_name=os.environ["PINECONE_INDEX"],
                    api_key=os.environ["PINECONE_API_KEY"]
                )
                print(f"Successfully processed URL: {url}")
            except Exception as e:
                print(f"Error processing URL {url}: {str(e)}")
                continue
                
    except Exception as e:
        print(f"Error in firecrawl_ingestion: {str(e)}")
        raise

if __name__ == "__main__":
    try:
        firecrawl_ingestion()
        # Uncomment to test the retriever
        # retriever = build_vector_retriever(os.environ["FIRECRAWL_API_KEY"], "https://stablediffusionapi.com/docs/stable-diffusion-api/img2img")
    except Exception as e:
        print(f"Main execution error: {str(e)}")
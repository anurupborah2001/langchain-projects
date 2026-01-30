import os
try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

from langchain_openai import ChatOpenAI
from langchain.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain import hub
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains.retrieval import create_retrieval_chain
from langchain.prompts.prompt import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

if __name__ == "__main__":
  print("RAG === retrieving")
  
  def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)     

  embedding = HuggingFaceEmbeddings(
    model_name="BAAI/bge-large-en",
    model_kwargs={"device": "cpu"}  # or "cuda" if using GPU
  ) 
  
  llm = ChatOpenAI(
      base_url="https://models.inference.ai.azure.com",
      api_key=os.getenv("GITHUB_TOKEN"),
      model_name="gpt-4o-mini",
      temperature=0,
  )
  
  ## 1. Content generated without the Vector Database and solely from the LLM model
  prompt_template = "What is pinecode in machine learning?"
  chain = PromptTemplate.from_template(template=prompt_template) | llm
  result = chain.invoke(input={})
  print(result.content)
  

  ## 2. Content generated with Vector Model using RAG
  #https://smith.langchain.com/hub/langchain-ai/retrieval-qa-chat?organizationId=dc483df5-88fe-4399-8fb3-a09d3224d7bf
  vector_database = PineconeVectorStore(index_name=os.environ["PINECONE_INDEX"],embedding=embedding)
  retrieval_qa_chat_prompt = hub.pull("langchain-ai/retrieval-qa-chat")
  combine_docs_chain = create_stuff_documents_chain(llm,retrieval_qa_chat_prompt)
  retrieve_chain = create_retrieval_chain(retriever=vector_database.as_retriever(),combine_docs_chain=combine_docs_chain)
  result_agent = retrieve_chain.invoke(input={"input": prompt_template})
  print(result_agent)
  

  ## 3. Custom RAG Agent implementation with LCEL(Langchain Expression Language)
  custom_template = """
  Use the below context to answer the question at the end. Answer it in three to four lines and if you dont 
  know the answer dont try to make it up. ALways say thanks for asking at the end of the answer
  
  {context}
  
  Question : {question}
  
  Answer:
  """
  custom_rag_template = PromptTemplate.from_template(template=custom_template)  

  custom_chain = (
    {"context":  vector_database.as_retriever() | format_docs , "question":RunnablePassthrough()} |
     custom_rag_template |
     llm  
  )
  result_custom_rag = custom_chain.invoke(prompt_template)
  print(result_custom_rag.content)

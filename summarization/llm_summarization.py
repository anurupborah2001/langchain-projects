try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv(override=True)
except ImportError:
    pass
import os
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts.prompt import PromptTemplate
from langchain.chains.summarize import load_summarize_chain
from langchain.chains.combine_documents.reduce import ReduceDocumentsChain
from langchain.chains.combine_documents.stuff import StuffDocumentsChain, create_stuff_documents_chain
from langchain.chains.combine_documents.map_reduce import MapReduceDocumentsChain
from langchain.chains.mapreduce import MapReduceChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import LLMChain
from langchain_core.runnables import RunnableSequence, RunnableParallel
from langchain_core.documents import Document

llm = ChatOpenAI(
  base_url="https://models.inference.ai.azure.com",
  api_key=os.getenv("GITHUB_TOKEN"),
  model_name="gpt-4o-mini",
  temperature=0,
)

##Bluewillow.ai

def summarization(strategy="stuff"):
  try:
    pdf_path = "pdf/lotr/the_lord_of_rings_full_series.pdf"  # Update with actual path
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
  except FileNotFoundError:
    print(f"Error: PDF file not found at {pdf_path}")
    exit(1)

  #initiate text splitter
  text_splitting = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
  split_docs = text_splitting.split_documents(documents=documents)
  subset_docs = split_docs[:3]

  if strategy == "stuff":
    ## 1. Stuffing Summarization
    ## Define prompt for Stuff method (processes all documents at once)
    """
    Stuff Chain:

    1. Combines all documents into one prompt for summarization.
    2. Limited to a single chunk in this example to avoid token limit errors, as Stuff fails if the input exceeds the model's context window.
    3. Suitable for small PDFs or pre-chunked content.
    """
    stuff_prompt_template = """
    Write a concise summary of the following text:
    {text}
    SUMMARY
    """
    stuff_prompt = PromptTemplate(template=stuff_prompt_template, input_variables=["text"])
    stuff_chain = load_summarize_chain(
      llm=llm, 
      chain_type="stuff",
      verbose=True,
      prompt=stuff_prompt,
      input_key="input_documents",
      output_key="output_text")
    try:
      stuff_summary = stuff_chain.run(subset_docs)
      print("Stuff Summary")
      print(stuff_summary)
    except Exception as e:
      print("Stuff Chain failed due to token limit:", str(e))
      
  elif strategy == "map_reduce":
    ## Map Redice Summarization
    """
    MapReduce Chain:
    1. Summarizes each chunk independently (map step) and combines the summaries into a final summary (reduce step).
    2. Scales well for large PDFs by processing chunks in parallel, with a token_max of 4000 to handle cumulative summary tokens.
    3. May lose some context between chunks.
    """
    
    # --- MapReduce Chain ---
    # Define map prompt
    map_prompt_template = """
    Summarize the following text in a concise manner:
    {context}
    SUMMARY:
    """
    map_prompt = PromptTemplate.from_template(map_prompt_template)

    # Define reduce prompt
    reduce_prompt_template = """
    The following is a set of summaries:
    {context}
    Combine these into a single, concise summary capturing the main themes.
    FINAL SUMMARY:
    """
    reduce_prompt = PromptTemplate.from_template(reduce_prompt_template)

    # Create map chain as a RunnableSequence
    map_chain = map_prompt | llm

    # Create reduce chain
    reduce_chain = create_stuff_documents_chain(
        llm=llm,
        prompt=reduce_prompt
    )

    # Custom MapReduce implementation
    def map_step(docs):
        """Map step: Summarize each document"""
        return [Document(page_content=map_chain.invoke({"context": doc.page_content}).content) for doc in docs]

    def reduce_step(mapped_docs):
        """Reduce step: Combine summaries"""
        return reduce_chain.invoke(mapped_docs)

    # Combine into a MapReduce chain
    map_reduce_runnable = RunnableSequence(
        lambda x: map_step(x["input_documents"]),
        reduce_step
    )

    # Run MapReduce chain
    try:
        map_reduce_summary = map_reduce_runnable.invoke({"input_documents": split_docs})
        print("MapReduce Summary:")
        print(map_reduce_summary)
    except Exception as e:
        print("MapReduce Chain failed:", str(e))
    
  elif strategy == "refine":
    ## Refine strategy
    initial_refine_prompt_template = """
    Write a concise summary of the following text:
    {text}
    INITIAL SUMMARY:
    """
    initial_refine_prompt =  PromptTemplate(template=initial_refine_prompt_template, input_variables=["text"])
    

    refine_prompt_template = """
    Here is the current summary:
    {current_summary}
    Refine it by incorporating key points from the below text:
    {text}
    REFINED SUMMARY:
    """
    refine_prompt = PromptTemplate(template=refine_prompt_template, input_variables=["current_summary","text"])
    
    # Set up the Refine chain
    refine_chain = load_summarize_chain(
      llm=llm,
      chain_type="refine",
      question_prompt=initial_refine_prompt,
      refine_prompt=refine_prompt,
      verbose=True,
      return_intermediate_steps=True,
      input_key="input_documents",
      output_key="output_text"
    )
    # Run Refine chain
    try:
        refine_summary = refine_chain.invoke({"input_documents": split_docs})["output_text"]
        print("Refine Summary:")
        print(refine_summary)
    except Exception as e:
        print("Refine Chain failed:", str(e))
        
  print("\n" + "-"*50 + "\n")
  ## Refine Summarization

if __name__ == "__main__":
  summarization(strategy="refine")


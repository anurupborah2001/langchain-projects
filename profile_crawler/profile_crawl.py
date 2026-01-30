try:
    # load environment variables from .env file (requires `python-dotenv`)
    from dotenv import load_dotenv

    load_dotenv(override=True)
except ImportError:
    pass
import os
from typing import Tuple
from langchain.prompts.prompt import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

from agents.linkedin_lookup_agent import linked_url_look_up_agent
from agents.twitter_lookup_agent import twitter_profile_look_up_agent
from services.linkedin_scrapein import scrape_linkedin_profile
from services.twitter_tweepy import scrape_user_twitter_record
from parser.output_parser_json import summary_parser, Summary

##Using open AI model for free:
# https://github.com/Zooshi/openai/blob/main/github_openai.py

# Tweepy - Package to get information from Twitter. Wrapper around twitter API
# Scrapin - API to get the linkedin information of a user

##Reference:
# https://github.com/emarco177/ice_breaker

## Mistal model may not be performing well for summarizing but its good for creativity like write a song about pizza
# summary_template = """
# Write a song about pizza
# """

## https://langchaincourse.notion.site/1a342623556380c4baa3daba95f6e34f?v=1a3426235563803cbca7000c39ebfa23

##Langsmith: Langsmith is used for observability of the LLM apps or Generative AI apps:
# LangSmith can trace the below metrices:
# 1. LLM calls
# 2. Tools Usage
# 3. LLM Model Latency
# 4. Token Count
# 5. Cost

##Real-Time Projects:
# Hoppy Copy
# AISDR
# IceBreaker AI

##Bluewillow.ai

##To Solve issued for LLM AI:
## 1. Dicord Community url: https://discord.com/invite/EhHM494gKN
## 2. https://chat.langchain.com
## 3. Langchain Slack community: https://langchaincommunity.slack.com/


##Security for safeguarding prompt injestion
### 1. LLM Guard

# Generate Children stories with the help of AI
## https://www.wemadeastory.com/login

##  Your Second Brain, Empowered by Generative AI
## We upload the docs or any information index it in Quivr and based on semantic context search ot will reply with the answer using RAG
## https://github.com/QuivrHQ/quivr
## https://www.quivr.com/

## Security creates a agent called Socrates, which resolves and remediates alerts with undetermiditate step. Using the security tools as Agents when security alerts arises.
## https://torq.io/

## Auto GPT: https://agpt.co/ | GPT Engineer: https://github.com/AntonOsika/gpt-engineer || baby AGI https://babyagi.org/ (it incorporates Vector Store to implement known as Long term memory using advanced semantic search to acieve advanced capabilities)
## They are trying to create Agents that talk to each other mimicing human behaviour, solving complex tasks building autonomous agents.

## https://gorilla.cs.berkeley.edu/

## https://www.copilotkit.ai/

## CoAgents are used in CopilotKit to seamlessly integrate with langGraph

### LLM Ops
    ###1. Langsmith
    ### 2. Pezzo(Prompt management , tracing, monitoring)
    
### https://blog.langchain.dev/

def get_user_info_based_on_name(name: str) -> Tuple[Summary, str]:
    # llm = ChatOpenAI(temperature=0, model_name="gpt-3.5-turbo")
    llm = ChatOpenAI(
        base_url="https://models.inference.ai.azure.com",
        api_key=os.getenv("GITHUB_TOKEN"),
        model_name="gpt-4o-mini",
        temperature=0,
    )
    ##Using Ollama
    # llm = ChatOllama(model="llama3", temperature=0)
    # llm = ChatOllama(model="mistral", temperature=0)

    ## is mock needed
    mock = False
    # calling the linkedin agent
    linked_url = linked_url_look_up_agent(name)
    linkedin_data = scrape_linkedin_profile(linkedin_profile_url=linked_url, mock=mock)

    # calling the twitter agent
    twitter_profile_name = twitter_profile_look_up_agent(name)
    twitter_posts = scrape_user_twitter_record(username=twitter_profile_name, mock=mock)

    ## 1. using standard String Output Parser
    # summary_template = """
    # given the information about a person from linkedin  {information}
    # and the twitter post {twitter_posts} from the user I want you to create:
    # 1. A short summary
    # 2. two interesting facts about them
    # """
    # summary_prompt_template = PromptTemplate(
    #     input_variables=["information","twitter_posts"],
    #     template=summary_template
    # )
    # chain = summary_prompt_template | llm | StrOutputParser()

    ##2.  Using Pydantic Output Parser
    summary_pydantic_parser_template = """
    given the information about a person from linkedin  {linkedin_information}
    and the twitter post {twitter_posts} from the user I want you to create:
    1. A short summary
    2. two interesting facts about them
    
    Use both information from twitter and Linkedin
    \n{format_instructions}
    """
    summary_pydantic_parser_prompt_template = PromptTemplate(
        input_variables=["linkedin_information", "twitter_posts"],
        template=summary_pydantic_parser_template,
        partial_variables={
            "format_instructions": summary_parser.get_format_instructions()
        },
    )
    chain = summary_pydantic_parser_prompt_template | llm | summary_parser

    res = chain.invoke(
        input={"linkedin_information": linkedin_data, "twitter_posts": twitter_posts}
    )
    print(res)
    return res, linkedin_data.get("photoUrl")


if __name__ == "__main__":
    print("Hello LangChain")
    get_user_info_based_on_name(name="Harrison Chase")

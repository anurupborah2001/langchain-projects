import os
from langchain.embeddings.base import Embeddings
from typing import List
from azure.core.credentials import AzureKeyCredential
from azure.ai.inference import EmbeddingsClient

import openai

class AzureInferenceEmbedding(Embeddings):
    def __init__(self, endpoint: str, token: str, model_name: str):
        self.client = EmbeddingsClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(token)
        )
        self.model = model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
      MAX_TOKENS = 64000
      AVG_CHARS_PER_TOKEN = 4
      MAX_CHARS = MAX_TOKENS * AVG_CHARS_PER_TOKEN

      batches = []
      batch = []
      current_chars = 0

      for text in texts:
          if current_chars + len(text) > MAX_CHARS:
              batches.append(batch)
              batch = [text]
              current_chars = len(text)
          else:
              batch.append(text)
              current_chars += len(text)

      if batch:
          batches.append(batch)

      embeddings = []
      for batch in batches:
          response = self.client.embed(input=batch, model=self.model)
          embeddings.extend([item.embedding for item in response.data])

      return embeddings

    def embed_query(self, text: str) -> List[float]:
        response = self.client.embed(input=[text], model=self.model)
        return response.data[0].embedding
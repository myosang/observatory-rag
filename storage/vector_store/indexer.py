from langchain_community.chat_models import ChatOllama
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from pydantic import BaseModel
import re

def clean_query(rewritten_query_list: list):
    cleaned = []

    for q in rewritten_query_list:
        q = q.strip()                      # remove surrounding whitespace
        q = q.strip('"\'')                # remove surrounding quotes
        q = re.sub(r'\s+', ' ', q)        # collapse multiple spaces
        q = re.sub(r'^[0-9]+[\.\)]\s*', '', q)  # remove numbering like "1." or "2)"
        cleaned.append(q)

    return cleaned

def add_documents_to_vectore_store(documents: list, embeddings: OllamaEmbeddings, vector_store: Chroma):
    ids = vector_store.add_documents(documents)
    return ids

def rewrite_query(query_list: list, llm: ChatOllama):
    rewritten_query = []
    for query in query_list:
        query_rewirte_prompt = f"""You are a helpful assistant that takes a user's query and turns it into a semantically clearer query so that it can be used in a semantic similarity search on a vector database to return the most similar chunks of content based on the rewritten query. Please make no comments, just return the rewritten query. query: {query}, ai: """
        rewritten_query.append(llm.invoke(query_rewirte_prompt).content.strip())

    return rewritten_query
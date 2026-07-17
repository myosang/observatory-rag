from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import FlashrankRerank
from langchain_chroma import Chroma
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import PromptTemplate

# Format invoked context to be a single string
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def define_retriever(vector_store: Chroma):
    """
    This returns documents retriever that contains reranking layer.
    """
    retriever = vector_store.as_retriever()

    # reranker
    compressor = FlashrankRerank(
        model="ms-marco-MiniLM-L-12-v2", 
        top_n=3,                         
        score_threshold=0.0
    )

    # update default retriever to the contextual compression retriever
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=retriever
    )

    return compression_retriever

def make_retrieval(retriever: ContextualCompressionRetriever, retrieval_query: list):
    """
    Retrieve the releant chunks of documents with rewritten query and sort the chunks by its relevance score.
    """
    retrieval_result = []
    for item in retrieval_query:
        retrieval_result.append(retriever.invoke(item['rewritten_query']))

    sorted_retrieval_result = []
    for docs in retrieval_result:
        sorted_retrieval_result.append(sorted(
            docs,
            key=lambda x: x.metadata.get('relevance_score', 0),
            reverse=True
        )
    )
    sorted_retrieval_result = process_relevance_score(sorted_retrieval_result)

    return sorted_retrieval_result

def process_relevance_score(sorted_retrieval_result: list):
    for item in sorted_retrieval_result:
        for doc in item:
            doc.metadata["relevance_score"] = float(doc.metadata["relevance_score"] )
    return sorted_retrieval_result 


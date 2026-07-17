from langchain_community.chat_models import ChatOllama
from langchain.retrievers import ContextualCompressionRetriever
from langchain_core.prompts import PromptTemplate

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

class RAGChain:
    def __init__(
            self,
            llm: ChatOllama,
            retriever: ContextualCompressionRetriever,
            prompt: PromptTemplate
    ):
        self.llm = llm
        self.retriever = retriever
        self.prompt = prompt

    # TODO: Think whether here the retrieval should be included or it can be separated. Currently it is separated and the output of retrieval is given together.
    def invoke(self, query: str, retrieval_result: list):
        context = format_docs(retrieval_result)
        final_prompt = self.prompt.format(context=context, query=query)
        return self.llm.invoke(final_prompt)
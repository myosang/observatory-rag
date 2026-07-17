from langchain_core.prompts import PromptTemplate

prompt_template = """Use the context provided to answer the user's question below. If you don't know the answer based on the question provided, tell the user that you do not know the answer to their question based on the context provided and that you are sorry

context: {context}

question: {query}

answer: """

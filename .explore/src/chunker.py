from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_pages(
    pages,
    chunk_size=1000,
    chunk_overlap=200
):
    """
    Split extracted PDF pages into LangChain Documents.
    """
    # Split document by separators
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    documents = []

    for page in pages:
        chunks = splitter.create_documents(
            # takes the list of strings
            [page["text"]], 
            metadatas=[
                {
                    "page": page["page"],
                    "source": page["source"],
                }
            ],
        )

        documents.extend(chunks)

    return documents
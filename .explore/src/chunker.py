from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_pages(
    pages,
    chunk_size=1000,
    chunk_overlap=200
):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True # character id tracks
    )

    documents = []
    chunk_id = 0

    for page in pages:
        chunks = splitter.create_documents(
            [page["text"]],
            metadatas=[{
                "page": page["page"],
                "source": page["source"],
            }],
        )

        for chunk in chunks:
            chunk.metadata["id"] = chunk_id
            chunk_id += 1

        documents.extend(chunks)

    return documents
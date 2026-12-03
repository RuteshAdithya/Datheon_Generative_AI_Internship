
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(
    documents: list[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[Document]:
    """
    Split loaded documents into smaller overlapping chunks.

    Preserves source and page metadata.
    """

    if not documents:
        raise ValueError("Documents list cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No text chunks were generated.")

    # Add unique chunk identifiers and metadata
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = index

    return chunks


if __name__ == "__main__":

    from app.document_loader import load_pdf_documents

    pdf_path = "data/sample.pdf"

    print("\nLoading PDF...")
    documents = load_pdf_documents(pdf_path)

    print(f"Pages loaded: {len(documents)}")

    print("\nSplitting documents...")
    chunks = split_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    print("\nFirst 3 chunks:")

    for chunk in chunks[:3]:
        print("\n---------------------------")
        print("Chunk ID:", chunk.metadata["chunk_id"])
        print("Source:", chunk.metadata["source"])
        print("Page:", chunk.metadata["page"])
        print("Characters:", len(chunk.page_content))
        print("Content:", chunk.page_content[:250])

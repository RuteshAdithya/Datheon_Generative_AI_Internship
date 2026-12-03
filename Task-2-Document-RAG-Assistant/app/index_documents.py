
from pathlib import Path

from langchain_chroma import Chroma

from app.document_loader import load_pdf_documents
from app.text_splitter import split_documents
from app.vector_store import (
    build_vector_store,
    create_embeddings,
    COLLECTION_NAME,
    VECTOR_DB_PATH
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_PATH = PROJECT_ROOT / "data" / "sample.pdf"


def index_pdf():

    print("\n" + "=" * 50)
    print("     DOCUMENT INDEXING PIPELINE")
    print("=" * 50)

    # Step 1: Load PDF
    print("\n[1/4] Loading PDF...")

    documents = load_pdf_documents(str(PDF_PATH))

    print(f"Pages loaded: {len(documents)}")

    # Step 2: Split documents
    print("\n[2/4] Splitting documents...")

    chunks = split_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=200
    )

    print(f"Total chunks generated: {len(chunks)}")

    # Step 3: Remove previous collection
    print("\n[3/4] Preparing ChromaDB...")

    VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

    old_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=create_embeddings(),
        persist_directory=str(VECTOR_DB_PATH)
    )

    old_store.delete_collection()

    print("Previous collection cleared.")

    # Step 4: Generate embeddings and store
    print("\n[4/4] Generating embeddings...")

    vector_store = build_vector_store(
        chunks,
        batch_size=64
    )

    total_vectors = vector_store._collection.count()

    print("\n" + "=" * 50)
    print("       INDEXING COMPLETED")
    print("=" * 50)

    print(f"PDF pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Stored vectors: {total_vectors}")
    print(f"Database: {VECTOR_DB_PATH}")

    if total_vectors != len(chunks):
        raise RuntimeError("Vector count does not match chunk count.")

    print("\nSUCCESS: All document chunks indexed!")


if __name__ == "__main__":
    index_pdf()

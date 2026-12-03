
import hashlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# Configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "datheon_documents"

VECTOR_DB_PATH = Path(__file__).resolve().parent.parent / "vector_db"


def create_embeddings():
    """Initialize the HuggingFace embedding model."""

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def build_vector_store(chunks, batch_size=64):
    """
    Convert document chunks into embeddings
    and store them in persistent ChromaDB.
    """

    if not chunks:
        raise ValueError("No document chunks provided.")

    print("\nInitializing embedding model...")

    embeddings = create_embeddings()

    print("Connecting to ChromaDB...")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH)
    )

    print(f"Total chunks to process: {len(chunks)}")

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        ids = []

        for document in batch:
            metadata = document.metadata

            unique_text = (
                str(metadata.get("source", "unknown"))
                + str(metadata.get("page", "unknown"))
                + str(metadata.get("chunk_id", "unknown"))
                + document.page_content
            )

            document_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(document_id)

        vector_store.add_documents(
            documents=batch,
            ids=ids
        )

        processed = min(start + batch_size, len(chunks))

        print(f"Embedded and stored: {processed}/{len(chunks)}")

    print("\nVector database created successfully!")
    print(f"Database location: {VECTOR_DB_PATH}")

    return vector_store


def load_vector_store():
    """Load an existing persistent ChromaDB database."""

    embeddings = create_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_PATH)
    )

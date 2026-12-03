
import pytest

from langchain_core.documents import Document

from app.text_splitter import split_documents


def test_split_documents_creates_chunks():

    documents = [
        Document(
            page_content="Artificial intelligence " * 200,
            metadata={"source": "sample.pdf", "page": 1}
        )
    ]

    chunks = split_documents(
        documents,
        chunk_size=200,
        chunk_overlap=40
    )

    assert len(chunks) > 1


def test_chunk_metadata_is_preserved():

    documents = [
        Document(
            page_content="Machine learning " * 100,
            metadata={"source": "sample.pdf", "page": 5}
        )
    ]

    chunks = split_documents(documents)

    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 5


def test_chunk_ids_are_unique():

    documents = [
        Document(
            page_content="Deep learning " * 200,
            metadata={"source": "sample.pdf", "page": 1}
        )
    ]

    chunks = split_documents(documents)

    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_documents_are_rejected():

    with pytest.raises(ValueError):
        split_documents([])


def test_invalid_chunk_size_is_rejected():

    documents = [
        Document(page_content="Sample document text")
    ]

    with pytest.raises(ValueError):
        split_documents(documents, chunk_size=0)


def test_overlap_must_be_smaller_than_chunk_size():

    documents = [
        Document(page_content="Sample document text")
    ]

    with pytest.raises(ValueError):
        split_documents(
            documents,
            chunk_size=100,
            chunk_overlap=100
        )

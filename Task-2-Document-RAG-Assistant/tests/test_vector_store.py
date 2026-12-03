
from langchain_core.documents import Document

from app.vector_store import (
    build_vector_store,
    load_vector_store
)


def test_vector_store_creation():

    chunks = [
        Document(
            page_content="A heart attack occurs when blood flow to the heart is blocked.",
            metadata={"source": "sample.pdf", "page": 1}
        ),
        Document(
            page_content="Diabetes is a chronic condition affecting blood glucose levels.",
            metadata={"source": "sample.pdf", "page": 2}
        ),
        Document(
            page_content="Blood pressure measures the force of blood against artery walls.",
            metadata={"source": "sample.pdf", "page": 3}
        )
    ]

    vector_store = build_vector_store(chunks)

    results = vector_store.similarity_search(
        "What happens during a heart attack?",
        k=2
    )

    assert len(results) > 0

    print("\nRetrieved documents:")

    for result in results:
        print(result.page_content)
        print(result.metadata)


def test_existing_vector_store_loads():

    vector_store = load_vector_store()

    assert vector_store is not None

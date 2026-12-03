
from app.vector_store import load_vector_store


def get_retriever(k=4):
    """
    Create a retriever that returns the most relevant
    document chunks from ChromaDB.
    """

    vector_store = load_vector_store()

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    return retriever


def retrieve_documents(question, k=4):
    """
    Retrieve relevant document chunks for a question.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    retriever = get_retriever(k)

    documents = retriever.invoke(question)

    return documents


if __name__ == "__main__":

    question = input("\nEnter your question: ")

    results = retrieve_documents(question)

    print("\nRETRIEVED DOCUMENTS")
    print("=" * 50)

    for index, document in enumerate(results, start=1):

        print(f"\nDocument {index}")
        print(f"Source: {document.metadata.get('source')}")
        print(f"Page: {document.metadata.get('page')}")
        print(f"Content:\n{document.page_content}")
        print("-" * 50)

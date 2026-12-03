
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from app.retriever import retrieve_documents


# Load environment variables from the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

GEMINI_MODEL = "gemini-3.5-flash-lite"


def get_gemini_client():
    """Initialize the Gemini API client."""

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    return genai.Client(api_key=api_key)


def build_context(documents):
    """Build context with source filename and original PDF page."""

    context_parts = []
    sources = []

    for document in documents:
        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page", "Unknown")

        context_parts.append(
            f"""
[Source: {source}, Page: {page}]

{document.page_content}
"""
        )

        source_info = {
            "source": source,
            "page": page
        }

        if source_info not in sources:
            sources.append(source_info)

    return "\n\n".join(context_parts), sources


def generate_answer(question, context):
    """Generate an answer using only retrieved document context."""

    client = get_gemini_client()

    prompt = f"""
You are a document question-answering assistant.

Answer the user's question using ONLY the supplied document context.

STRICT RULES:

1. Do not use outside knowledge.
2. Do not invent facts or information.
3. If the answer is not available in the context, respond:
   "I could not find the answer in the provided documents."
4. Provide clear and relevant answers.
5. Add inline source citations for factual claims.
6. Citations must use the exact source filename and page
   numbers provided in the context.
7. Never invent source filenames or page numbers.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    answer = response.text

    if not answer:
        raise RuntimeError("Gemini returned an empty response.")

    return answer.strip()


def answer_question(question, k=4):
    """
    Complete RAG pipeline:

    1. Validate user question.
    2. Retrieve relevant document chunks.
    3. Build context with source metadata.
    4. Generate a grounded Gemini answer.
    5. Return answer and source references.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve relevant chunks
    documents = retrieve_documents(
        question=question.strip(),
        k=k
    )

    if not documents:
        return {
            "answer": (
                "I could not find the answer "
                "in the provided documents."
            ),
            "sources": [],
            "retrieved_chunks": 0
        }

    # Step 2: Prepare document context
    context, sources = build_context(documents)

    # Step 3: Generate answer
    answer = generate_answer(
        question=question.strip(),
        context=context
    )

    # Step 4: Return structured result
    return {
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": len(documents)
    }


if __name__ == "__main__":

    print("\nDOCUMENT Q&A ASSISTANT")
    print("=" * 50)

    while True:

        question = input("\nAsk a question (or type exit): ")

        if question.strip().lower() == "exit":
            print("Goodbye!")
            break

        try:
            result = answer_question(question)

            print("\nANSWER")
            print("-" * 50)
            print(result["answer"])

            print("\nSOURCE REFERENCES")
            print("-" * 50)

            for source in result["sources"]:
                print(
                    f"File: {source['source']} | "
                    f"Page: {source['page']}"
                )

            print(
                f"\nRetrieved chunks: "
                f"{result['retrieved_chunks']}"
            )

        except Exception as error:
            print(f"\nError: {error}")

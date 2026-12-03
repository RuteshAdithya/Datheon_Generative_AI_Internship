
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf_documents(file_path: str) -> list[Document]:
    """
    Load a PDF and return its pages as LangChain Documents.

    Each document contains:
    - Page text
    - Source filename
    - Original page number (1-based)
    """

    pdf_path = Path(file_path)

    # Validate file existence
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # Validate file extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            "Only PDF files are supported."
        )

    try:
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()

    except Exception as exc:
        raise ValueError(
            f"Unable to read PDF: {exc}"
        ) from exc

    if not documents:
        raise ValueError(
            "The PDF does not contain any pages."
        )

    # Remove pages without extractable text
    valid_documents = []

    for document in documents:
        page_text = document.page_content.strip()

        if not page_text:
            continue

        original_page = document.metadata.get("page", 0)

        document.metadata.update({
            "source": pdf_path.name,
            "page": int(original_page) + 1
        })

        valid_documents.append(document)

    if not valid_documents:
        raise ValueError(
            "No extractable text found in the PDF."
        )

    return valid_documents


if __name__ == "__main__":

    sample_pdf = Path("data/sample.pdf")

    try:
        pages = load_pdf_documents(str(sample_pdf))

        print("\nPDF LOADING SUCCESSFUL")
        print("=====================")

        print(f"Total pages extracted: {len(pages)}")

        for page in pages:
            print("\nPage:", page.metadata["page"])
            print("Source:", page.metadata["source"])
            print("Text preview:")
            print(page.page_content[:300])

    except (FileNotFoundError, ValueError) as error:
        print("\nPDF LOADING ERROR:", error)

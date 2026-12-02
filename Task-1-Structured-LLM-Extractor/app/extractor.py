
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import ValidationError

from app.prompts import SYSTEM_INSTRUCTION, build_invoice_prompt
from app.schemas import InvoiceData


# Load environment variables from Task 1 directory
TASK_DIR = Path(__file__).resolve().parents[1]
load_dotenv(TASK_DIR / ".env")


class InvoiceExtractionError(Exception):
    """Raised when invoice extraction fails."""


def extract_invoice(invoice_text: str) -> InvoiceData:
    """
    Extract structured invoice information using Google Gemini.

    Args:
        invoice_text: Raw, unstructured invoice text.

    Returns:
        Validated InvoiceData object.

    Raises:
        ValueError: If input text is empty.
        InvoiceExtractionError: If API extraction or validation fails.
    """

    if not invoice_text or not invoice_text.strip():
        raise ValueError("Invoice text cannot be empty.")

    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    if not api_key or api_key == "your_gemini_api_key_here":
        raise InvoiceExtractionError(
            "Gemini API key is missing. Configure GEMINI_API_KEY "
            "inside the Task 1 .env file."
        )

    try:
        client = genai.Client(api_key=api_key)

        prompt = build_invoice_prompt(invoice_text)

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                temperature=0
            )
        )

        if not response.text:
            raise InvoiceExtractionError(
                "Gemini returned an empty response."
            )

        # Validate Gemini's JSON response using Pydantic
        invoice = InvoiceData.model_validate_json(response.text)

        return invoice

    except ValidationError as exc:
        raise InvoiceExtractionError(
            f"Gemini returned invalid invoice data: {exc}"
        ) from exc

    except InvoiceExtractionError:
        raise

    except Exception as exc:
        raise InvoiceExtractionError(
            f"Gemini API extraction failed: {exc}"
        ) from exc

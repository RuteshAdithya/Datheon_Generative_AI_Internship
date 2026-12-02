
import json
from pathlib import Path

from app.extractor import extract_invoice, InvoiceExtractionError


def main():
    """Run invoice extraction on the sample invoice."""

    task_dir = Path(__file__).resolve().parents[1]
    invoice_path = task_dir / "data" / "sample_invoice.txt"

    print("\n====================================")
    print("   AI INVOICE EXTRACTION SYSTEM")
    print("====================================\n")

    if not invoice_path.exists():
        print(f"Invoice file not found: {invoice_path}")
        return

    # Read invoice document
    invoice_text = invoice_path.read_text(encoding="utf-8")

    print("Reading invoice document...")
    print("Connecting to Google Gemini...\n")

    try:
        invoice = extract_invoice(invoice_text)

        print("SUCCESS: Invoice extracted and validated!\n")

        result = invoice.model_dump()

        print("STRUCTURED JSON OUTPUT:")
        print(json.dumps(result, indent=4, ensure_ascii=False))

        # Save extracted JSON
        output_path = task_dir / "data" / "extracted_invoice.json"

        output_path.write_text(
            json.dumps(result, indent=4, ensure_ascii=False),
            encoding="utf-8"
        )

        print(f"\nJSON saved successfully: {output_path}")

    except (InvoiceExtractionError, ValueError) as exc:
        print(f"\nEXTRACTION ERROR: {exc}")


if __name__ == "__main__":
    main()

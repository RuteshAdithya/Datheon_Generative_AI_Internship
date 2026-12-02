
import pytest

from app.prompts import build_invoice_prompt


def test_prompt_contains_invoice_content():
    prompt = build_invoice_prompt(
        "Invoice Number: INV-001"
    )

    assert "INV-001" in prompt
    assert "DOCUMENT CONTENT" in prompt


def test_empty_invoice_is_rejected():
    with pytest.raises(ValueError):
        build_invoice_prompt("")


def test_whitespace_invoice_is_rejected():
    with pytest.raises(ValueError):
        build_invoice_prompt("   ")

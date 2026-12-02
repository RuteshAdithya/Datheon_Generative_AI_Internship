
import pytest
from pydantic import ValidationError

from app.schemas import InvoiceData, InvoiceLineItem


def test_valid_invoice():
    invoice = InvoiceData(
        invoice_number="INV-001",
        vendor_name="ABC Technologies",
        invoice_date="2026-11-25",
        due_date="2026-12-10",
        currency="INR",
        subtotal=92000,
        tax_amount=16560,
        total_amount=108560,
    )

    assert invoice.invoice_number == "INV-001"
    assert invoice.total_amount == 108560


def test_missing_fields_are_allowed():
    invoice = InvoiceData()

    assert invoice.invoice_number is None
    assert invoice.vendor_name is None
    assert invoice.line_items == []


def test_invalid_date_is_rejected():
    with pytest.raises(ValidationError):
        InvoiceData(invoice_date="25-11-2026")


def test_negative_amount_is_rejected():
    with pytest.raises(ValidationError):
        InvoiceData(total_amount=-100)


def test_extra_fields_are_rejected():
    with pytest.raises(ValidationError):
        InvoiceData(unexpected_field="invalid")


def test_invoice_line_item():
    item = InvoiceLineItem(
        description="Laptop",
        quantity=2,
        unit_price=45000,
        line_total=90000,
    )

    assert item.line_total == 90000

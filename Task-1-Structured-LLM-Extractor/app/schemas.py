
from datetime import date
from typing import Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    AliasChoices,
)


class InvoiceLineItem(BaseModel):
    """Represents one product or service in an invoice."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(
        description="Description of the product or service."
    )

    quantity: Optional[float] = Field(
        default=None,
        ge=0,
        description="Number of units purchased."
    )

    unit_price: Optional[float] = Field(
        default=None,
        ge=0,
        description="Price per unit."
    )

    line_total: Optional[float] = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices("line_total", "amount"),
        description="Total price for this line item."
    )


class InvoiceData(BaseModel):
    """Validated structured representation of an invoice."""

    model_config = ConfigDict(extra="forbid")

    invoice_number: Optional[str] = Field(
        default=None,
        description="Unique invoice identifier."
    )

    vendor_name: Optional[str] = Field(
        default=None,
        description="Name of the company issuing the invoice."
    )

    vendor_address: Optional[str] = Field(
        default=None,
        description="Address of the vendor."
    )

    invoice_date: Optional[str] = Field(
        default=None,
        description="Invoice date in YYYY-MM-DD format."
    )

    due_date: Optional[str] = Field(
        default=None,
        description="Payment due date in YYYY-MM-DD format."
    )

    customer_name: Optional[str] = Field(
        default=None,
        description="Name of the customer receiving the invoice."
    )

    customer_address: Optional[str] = Field(
        default=None,
        description="Address of the customer."
    )

    currency: Optional[str] = Field(
        default=None,
        description="Currency code, such as INR or USD."
    )

    line_items: list[InvoiceLineItem] = Field(
        default_factory=list,
        description="List of products or services."
    )

    subtotal: Optional[float] = Field(
        default=None,
        ge=0,
        description="Invoice subtotal before taxes."
    )

    tax_amount: Optional[float] = Field(
        default=None,
        ge=0,
        description="Total tax amount."
    )

    total_amount: Optional[float] = Field(
        default=None,
        ge=0,
        validation_alias=AliasChoices(
            "total_amount",
            "grand_total"
        ),
        description="Final invoice amount."
    )

    @field_validator("invoice_date", "due_date")
    @classmethod
    def validate_dates(cls, value):
        if value is None:
            return value

        try:
            date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(
                "Date must follow YYYY-MM-DD format."
            ) from exc

        return value

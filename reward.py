"""Tiered JSON-format reward for invoice extraction."""
import json
import math

from jsonschema import Draft202012Validator

SCHEMA = {
    "type": "object",
    "required": ["vendor", "date", "amount", "currency"],
    "properties": {
        "vendor": {"type": "string"},
        "date": {"type": "string"},
        "amount": {"type": "number"},
        "currency": {"type": "string"},
    },
    "additionalProperties": False,
}
VALIDATOR = Draft202012Validator(SCHEMA)


def _invalid_constant(value):
    raise ValueError(f"Non-JSON constant: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate object key")
        result[key] = value
    return result


def score(completion: str, row: dict | None = None) -> float:
    """0: invalid JSON; 0.5: schema mismatch; 1: schema valid.

    This reward deliberately does not check extracted values against an invoice.
    Reasoning tags are not removed here: training must emit JSON only.
    """
    if not isinstance(completion, str):
        return 0.0
    try:
        value = json.loads(completion.strip(), parse_constant=_invalid_constant,
                           object_pairs_hook=_unique_object)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return 0.0
    if not VALIDATOR.is_valid(value):
        return 0.5
    amount = value["amount"]
    return 1.0 if isinstance(amount, int) or math.isfinite(amount) else 0.5


def eval_content(completion: str) -> str:
    """Drop a completed leading reasoning block for evaluation only."""
    text = completion.strip()
    if text.startswith("<think>") and "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text

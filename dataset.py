"""Generate synthetic, disjoint prompts-only train/evaluation JSONL files."""
import json
from datetime import date, timedelta
from pathlib import Path

SYSTEM = ("Extract vendor, date, amount, currency from the invoice. "
          "Return exactly one JSON object with those four fields; amount must "
          "be a number. No markdown or explanation. /no-think")


def make_rows(count: int, offset: int = 0) -> list[dict]:
    rows = []
    currencies = ["USD", "EUR", "GBP", "JPY", "CAD"]
    for i in range(offset, offset + count):
        issued = date(2024, 1, 1) + timedelta(days=i)
        vendor = f"Example Vendor {i:04d}"
        amount = (10000 + i * 137) / 100
        currency = currencies[i % len(currencies)]
        patterns = [
            f"Invoice from {vendor}, dated {issued.isoformat()}. Total: {amount:.2f} {currency}.",
            f"Bill: {vendor} | {issued:%d/%m/%Y} | {currency} {amount:,.2f}",
            f"Supplier {vendor}; issued {issued:%B %d %Y}; payable {amount:.2f} ({currency}).",
        ]
        rows.append({"messages": [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": patterns[i % 3]}]})
    return rows


def write_data(directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, count, offset in [("train", 200, 0), ("eval", 50, 200)]:
        path = directory / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in make_rows(count, offset)),
                        encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def read_rows(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("Dataset is empty")
    for row in rows:
        messages = row.get("messages")
        if (not isinstance(messages, list) or not messages
                or any(m.get("role") not in {"system", "user"} or
                       not isinstance(m.get("content"), str) for m in messages)
                or not any(m["role"] == "user" for m in messages)):
            raise ValueError("Expected prompts-only system/user messages")
    return rows

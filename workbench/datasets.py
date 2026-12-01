"""Small demo datasets and bounded CSV conversion."""

from __future__ import annotations

import csv
import io
import keyword
import re
from pathlib import Path

from .schema import MAX_CELL_CHARS, MAX_DATA_CHARS, MAX_FIELDS, MAX_ROWS, RESERVED_FIELDS

EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "dspyui" / "example_data"

DATASETS = {
    "intent": {
        "label": "Support routing",
        "description": "Route fictional support requests with an exact-match metric.",
        "instructions": (
            "Route this support request. Return exactly one lowercase label: billing, "
            "account, or technical. Use account for access, login, or profile changes, "
            "billing for payment or invoices, and technical for product bugs or failed jobs."
        ),
        "input_fields": ["message"],
        "output_fields": ["route"],
    },
    "telling-jokes": {
        "label": "Tell a joke",
        "description": "Turn a topic into a short joke using Mike Taylor's DSPyUI examples.",
        "instructions": "Write one short and original joke about the topic.",
        "input_fields": ["topic"],
        "output_fields": ["joke"],
        "file": "telling_jokes.csv",
    },
    "rating-jokes": {
        "label": "Rate a joke",
        "description": "Classify a joke as funny or unfunny using the upstream examples.",
        "instructions": "Rate whether the joke is funny. Return exactly 1 for funny or 0 for unfunny.",
        "input_fields": ["joke", "topic"],
        "output_fields": ["funny"],
        "file": "rating_jokes.csv",
    },
    "rewriting-jokes": {
        "label": "Rewrite a joke",
        "description": "Rewrite jokes in the styles requested in the upstream dataset.",
        "instructions": "Rewrite the joke in the requested comedic style while preserving the punchline.",
        "input_fields": ["joke", "comedian"],
        "output_fields": ["rewritten_joke"],
        "file": "rewriting_jokes.csv",
    },
}

INTENT_EXAMPLES = [
    ("I paid twice for the same subscription yesterday.", "billing"),
    ("The export stops at 99% every time.", "technical"),
    ("Can you move my login to a different email address?", "account"),
    ("I need a copy of my invoice from April.", "billing"),
    ("A password reset email never arrives.", "account"),
    ("My saved filter crashes when I click Apply.", "technical"),
    ("Can you remove an old admin from our workspace?", "account"),
    ("An attachment previews at the wrong size.", "technical"),
    ("There is a new charge after I cancelled.", "billing"),
    ("The mobile app closes as soon as I sync.", "technical"),
    ("How can I set up a different authenticator?", "account"),
    ("Does the amount charged include tax?", "billing"),
    ("The report job has been marked running all morning.", "technical"),
    ("Can I get a receipt with our purchase order number?", "billing"),
    ("Switching browsers will not let me use my passkey.", "account"),
    ("The invoice total and card transaction do not match.", "billing"),
    ("The search results page is unexpectedly blank.", "technical"),
    ("How do I change the display name on my profile?", "account"),
]


def dataset_list() -> list[dict[str, str]]:
    return [
        {"id": key, "label": item["label"], "description": item["description"]}
        for key, item in DATASETS.items()
    ]


def load_dataset(key: str) -> dict:
    metadata = DATASETS[key]
    if "file" in metadata:
        data = parse_csv((EXAMPLE_DIR / metadata["file"]).read_text(encoding="utf-8"))["rows"]
    else:
        data = [{"message": message, "route": route} for message, route in INTENT_EXAMPLES]
    return {"id": key, "rows": data, **{name: value for name, value in metadata.items() if name != "file"}}


def parse_csv(source: str) -> dict:
    reader = csv.reader(io.StringIO(source.lstrip("\ufeff"), newline=""), strict=True)
    rows = []
    total_chars = 0
    try:
        fields = [cell.strip() for cell in next(reader, [])]
        if not 2 <= len(fields) <= MAX_FIELDS or len(set(fields)) != len(fields):
            raise ValueError(f"Use between 2 and {MAX_FIELDS} distinct CSV column names.")
        if any(
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,39}", field)
            or keyword.iskeyword(field)
            or field in RESERVED_FIELDS
            for field in fields
        ):
            raise ValueError("Use column names that start with a letter and contain letters, numbers, or underscores.")
        for row in reader:
            if not any(cell.strip() for cell in row):
                continue
            if len(row) != len(fields):
                raise ValueError(f"CSV line {reader.line_num} does not match the header.")
            if max(map(len, row)) > MAX_CELL_CHARS:
                raise ValueError(f"Keep each CSV cell within {MAX_CELL_CHARS:,} characters.")
            total_chars += sum(map(len, row))
            if total_chars > MAX_DATA_CHARS or len(rows) == MAX_ROWS:
                raise ValueError(f"Use at most {MAX_ROWS} rows and {MAX_DATA_CHARS:,} data characters.")
            rows.append(dict(zip(fields, row, strict=True)))
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV near line {reader.line_num}.") from exc
    if not rows:
        raise ValueError("Add at least one row after the CSV header.")
    return {"fields": fields, "rows": rows}

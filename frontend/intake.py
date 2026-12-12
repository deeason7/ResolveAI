"""Access and request validation for staff complaint intake."""

from __future__ import annotations

OPTIONAL_FIELDS = (
    ("company", "Company"),
    ("product", "Product"),
    ("sub_product", "Sub-product"),
    ("issue", "Issue"),
    ("sub_issue", "Sub-issue"),
    ("state", "State code"),
)


def can_submit_complaint(role: str | None, *, demo: bool) -> bool:
    return not demo and role in {"analyst", "admin"}


def complaint_payload(narrative: str, details: dict[str, str]) -> dict[str, str]:
    narrative = narrative.strip()
    if len(narrative) < 10:
        raise ValueError("Enter a complaint narrative of at least 10 characters.")

    payload = {"narrative": narrative}
    for field, _ in OPTIONAL_FIELDS:
        value = details.get(field, "").strip()
        if value:
            payload[field] = value

    state = payload.get("state")
    if state:
        if len(state) != 2 or not state.isascii() or not state.isalpha():
            raise ValueError("Enter a two-letter state code, or leave it blank.")
        payload["state"] = state.upper()
    return payload

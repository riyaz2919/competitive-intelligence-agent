from __future__ import annotations


def repair_mojibake(value: str) -> str:
    """Repair the common case where UTF-8 bytes were decoded as Windows-1252."""
    if not any(marker in value for marker in ("Ã", "Â", "â", "ð")):
        return value
    try:
        repaired = value.encode("cp1252").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return value
    original_markers = sum(value.count(marker) for marker in ("Ã", "Â", "â", "ð"))
    repaired_markers = sum(repaired.count(marker) for marker in ("Ã", "Â", "â", "ð"))
    return repaired if repaired_markers < original_markers else value

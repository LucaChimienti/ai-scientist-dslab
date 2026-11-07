"""Multiple-choice answer format: lowercase option labels as printed ("b", "iii"), comma-separated
when several options are selected ("a,c"). A multi-select item scores only when the selected set
equals the official set; the official answer itself decides whether an item is multi-select."""
import re

MC_ANSWER_PATTERN = r"^[a-z0-9]+(,[a-z0-9]+)*$"


def mc_labels(value) -> str | None:
    """Canonical selection (sorted, comma-joined) or None if malformed or a label repeats."""
    if not isinstance(value, str):
        return None
    labels = [v.strip() for v in value.strip().lower().split(",")]
    if not all(re.fullmatch(r"[a-z0-9]+", v) for v in labels) or len(set(labels)) != len(labels):
        return None
    return ",".join(sorted(labels))


def is_multi_select(reference: dict) -> bool:
    return reference.get("type") == "multiple_choice" and "," in str(reference.get("answer", ""))

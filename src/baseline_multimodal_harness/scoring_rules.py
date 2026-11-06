"""Explicit benchmark defaults; printed partial-credit rules always take precedence."""


def is_binary_one_point(reference: dict) -> bool:
    """An unqualified one-point item without a breakdown is worth either 0 or 1."""
    return (reference.get('type') == 'free_response'
            and reference.get('max_points') == 1
            and not reference.get('partial_credit')
            and not reference.get('grading_notes', '').strip())


def is_all_or_nothing(reference: dict) -> bool:
    """Unqualified references without a breakdown have no fractional awards."""
    return (reference.get('type') == 'free_response'
            and not reference.get('partial_credit')
            and not reference.get('grading_notes', '').strip())

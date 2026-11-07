"""Explicit benchmark defaults; printed partial-credit rules always take precedence."""


def is_binary_one_point(reference: dict) -> bool:
    """An unqualified item worth at most one point without a breakdown is worth 0 or its maximum."""
    return (reference.get('type') == 'free_response'
            and isinstance(reference.get('max_points'), (int, float))
            and 0 < reference['max_points'] <= 1
            and not reference.get('partial_credit')
            and not reference.get('grading_notes', '').strip())


def is_all_or_nothing(reference: dict) -> bool:
    """Unqualified references without a breakdown have no fractional awards."""
    return (reference.get('type') == 'free_response'
            and not reference.get('partial_credit')
            and not reference.get('grading_notes', '').strip())

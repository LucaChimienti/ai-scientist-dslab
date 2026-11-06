"""Exam-scoped multiple-select exception approved for PhysikIII/cv5arst3."""
from copy import deepcopy
from pathlib import Path

MULTI_SELECT_EXAM = 'PhysikIII/cv5arst3'


def exam_from_path(path) -> str:
    parts = Path(path).parts
    return MULTI_SELECT_EXAM if any(parts[i:i+2] == ('PhysikIII', 'cv5arst3') for i in range(len(parts)-1)) else ''


def schema_for_exam(schema: dict, exam_id: str) -> dict:
    if exam_id != MULTI_SELECT_EXAM:
        return schema
    result = deepcopy(schema)
    result['properties']['answers']['items']['allOf'][0]['then']['properties']['answer']['pattern'] = '^[a-z](,[a-z])*$'
    return result

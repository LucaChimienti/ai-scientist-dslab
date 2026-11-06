"""Bounded recovery without supplying gold answers or changing answer semantics."""
import json
import time

RECOVERY_POLICY = {'version': 1, 'max_attempts': 3, 'json_repair': 'invalid_backslash_escapes_only',
                   'coverage_retry': 'no_matching_ids_or_no_matching_question_types'}
RETRY_INSTRUCTION = '''
Read the attached exam images carefully. The question IDs in the formatting
examples are examples only: use the identifiers actually printed in THIS exam.
Answer all pages, not just the first page. Do not turn answer options into
separate questions. Distinguish free-response questions from multiple choice.
Return a single JSON object with an answers array. Double every LaTeX backslash
inside JSON strings. Do not reproduce sample answers or invent question IDs.
'''


def parse_json_response(text: str) -> tuple[dict, dict]:
    """Only repair escapes rejected by JSON; preserve raw text and report repairs.

    Do not repair truncation, quotes, commas, schema fields, IDs, or answers.
    Valid JSON escape sequences are left intact.
    """
    fixed = text
    repairs = 0
    while True:
        try:
            return json.loads(fixed), {'invalid_escape_repairs': repairs}
        except json.JSONDecodeError as exc:
            if exc.msg != 'Invalid \\escape' or repairs >= 10000 or fixed[exc.pos:exc.pos+1] != '\\':
                raise
            fixed = fixed[:exc.pos] + '\\' + fixed[exc.pos:]
            repairs += 1


def retryable_api_error(exc: Exception) -> bool:
    status = getattr(exc, 'status_code', None)
    if status is not None:
        return status in {408, 409, 429} or status >= 500
    return type(exc).__name__ in {'APIError', 'APIConnectionError', 'APITimeoutError', 'TimeoutError'}


def answer_coverage(data: dict, references: list[dict]) -> dict:
    expected = {a['question_id']: a['type'] for a in references}
    supplied = {a['question_id']: a['type'] for a in data['answers']}
    matched = sorted(set(expected) & set(supplied))
    typed = [key for key in matched if expected[key] == supplied[key]]
    return {'matched_ids': matched, 'matched_types': typed,
            'missing_ids': sorted(set(expected) - set(supplied)),
            'ignored_ids': sorted(set(supplied) - set(expected)),
            'unusable': not typed}


def run_with_recovery(run, make_attempt, *, references: list[dict], record_attempt,
                      read_json, write_json, base_prompt: str, max_attempts: int = 3):
    """Retry transport/format failures or unusable structure, never low scores.

    References are used locally for structural checks ONLY. No reference data is
    passed to run; corrective prompts are fixed and exam-independent.
    """
    for index in range(max_attempts):
        attempt = make_attempt()
        record_attempt(attempt)
        try:
            result = run(attempt, base_prompt + (RETRY_INSTRUCTION if index else ''))
        except Exception as exc:
            format_error = isinstance(exc, (json.JSONDecodeError, ValueError)) or type(exc).__name__ == 'ValidationError'
            if index + 1 == max_attempts or not (format_error or retryable_api_error(exc)):
                raise
            print(f'Automatic recovery {index + 1}/{max_attempts - 1}: {type(exc).__name__}; preserving attempt', flush=True)
            if retryable_api_error(exc):
                time.sleep(min(2 ** (index + 1), 8))
            continue
        coverage = answer_coverage(read_json(result), references)
        write_json(attempt / 'coverage.json', coverage)
        if coverage['unusable'] and index + 1 < max_attempts:
            print('Automatic recovery: no matching question types/IDs; retrying from exam images only', flush=True)
            continue
        return result
    raise RuntimeError('No recovery attempt produced an answer')

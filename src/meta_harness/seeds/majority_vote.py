"""Seed: self-consistency. Five answers sampled in parallel (temperature 0.7, baseline prompt); multiple
choice by majority vote over the selected option sets; free response chosen by one more request that
sees all candidates of a part and picks the most reliable (universal self-consistency)."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json

SAMPLES = 5
TEMPERATURE = 0.7

SELECT = """Below is a physics exam problem and, for some of its parts, several candidate answers written
independently. For each part, choose the candidate that is most likely correct: prefer the final result
that most candidates agree on, then the one whose derivation is physically sound and complete.

{problem}

Candidates:
{candidates}

Return one JSON object {{"choices": {{"<question_id>": <candidate number>, ...}}}} with one entry per part
listed above, and nothing else."""


def sample(model, tools, prompt):
    try:
        answers = tools.parse_json(model.chat(prompt, temperature=TEMPERATURE, json=True))
    except Exception:
        return None
    if tools.validate(answers) is not None:
        return None
    entries = answers if isinstance(answers, list) else answers.get("answers", list(answers.values()))
    return {a["question_id"]: a["answer"] for a in entries}


def label_set(answer):
    return ",".join(sorted(x.strip().lower() for x in str(answer).split(",") if x.strip()))


def solve(problem, model, tools):
    prompt = tools.default_prompt()
    with ThreadPoolExecutor(SAMPLES) as pool:
        samples = [s for s in pool.map(lambda _: sample(model, tools, prompt), range(SAMPLES)) if s]
    if not samples:  # fall back to one greedy answer
        answers = tools.parse_json(model.chat(prompt, json=True))
        if tools.validate(answers) is None:
            return answers
        raise ValueError("no valid sample")
    final = {}
    open_parts = []
    for part in problem["parts"]:
        qid = part["question_id"]
        if part["type"] == "multiple_choice":
            votes = Counter(label_set(s[qid]) for s in samples)
            best = votes.most_common(1)[0][0]
            final[qid] = next(s[qid] for s in samples if label_set(s[qid]) == best)
        elif len({s[qid].strip() for s in samples}) == 1:
            final[qid] = samples[0][qid]
        else:
            open_parts.append(qid)
            final[qid] = samples[0][qid]
    if open_parts:
        candidates = "\n\n".join(
            f"Part {qid}:\n" + "\n".join(f"  [{i + 1}] {s[qid]}" for i, s in enumerate(samples)) for qid in open_parts)
        try:
            reply = tools.parse_json(model.chat(SELECT.format(problem=tools.problem_text(), candidates=candidates),
                                                json=True))
            choices = reply.get("choices", {}) if isinstance(reply, dict) else {}
            for qid in open_parts:
                number = choices.get(qid)
                if isinstance(number, int) and 1 <= number <= len(samples):
                    final[qid] = samples[number - 1][qid]
        except Exception:
            pass  # keep the first sample's answers
    return {"answers": [{"question_id": p["question_id"], "type": p["type"], "answer": final[p["question_id"]]}
                        for p in problem["parts"]]}

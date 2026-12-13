"""Held-out v2 lift of the selected harness for all models (harness analysis, 2026-12-13). Scores only.

  python src/meta_harness/analysis_transfer.py

c011 (Apertus, Mistral, Gemma) and c900 = c011 without max_tokens caps (Gemma, strong models, Apertus thinking) vs
the c000 rerun (where it exists) and vs the benchmark text batch (Kimi-sweep batches 20261127T17*). Writes
data/meta_harness_analysis/transfer_v2.csv.
"""
import json, glob, random, statistics as st, csv
H = "data/benchmark_sets/benchmark_v2_meta_harness_text"
rows = []
rng = random.Random(20261213)
def boot(d):
    m = sorted(st.mean(rng.choices(d, k=len(d))) for _ in range(4000)); return m[100], m[3899]
def load(path):
    s = json.load(open(path, encoding="utf-8"))
    return {k: v["percentage"] for k, v in s["exams"].items() if v.get("status") == "scored" and v.get("percentage") is not None}
def batch(slug):
    p = glob.glob(f"data/mulidmodal_hanress_benchmark/{slug}__text/batches/20261127T17*/summary.json")
    if not p: return None
    b = json.load(open(p[0], encoding="utf-8"))
    return {e["exam_id"]: e["percentage"] for e in b["exams"] if e.get("percentage") is not None}
for cand in ("c011_plain_low_temp", "c900_c011_uncapped"):
    for d in sorted(glob.glob(f"{H}/{cand}/*/score.json")):
        slug = d.replace("\\", "/").split("/")[-2]
        h = load(d)
        for base_name, base in (("c000_rerun", load(f"{H}/c000_baseline/{slug}/score.json") if glob.glob(f"{H}/c000_baseline/{slug}/score.json") else None), ("benchmark", batch(slug))):
            if not base: continue
            com = sorted(set(h) & set(base)); dd = [h[e] - base[e] for e in com]; lo, hi = boot(dd)
            r = dict(candidate=cand, model=slug.split("__")[-1], baseline=base_name, exams=len(com), base=round(st.mean(base[e] for e in com), 2),
                     harness=round(st.mean(h[e] for e in com), 2), delta=round(st.mean(dd), 2), ci_low=round(lo, 2), ci_high=round(hi, 2),
                     better=sum(x > 0.01 for x in dd), worse=sum(x < -0.01 for x in dd))
            rows.append(r); print(r)
with open("data/meta_harness_analysis/transfer_v2.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

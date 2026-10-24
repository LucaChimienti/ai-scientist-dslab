"""Exact-match scorer for answer runs produced by src/answer_exams.py.

Scores the parts whose gold answer is checkable without a judge:
  choice      -> set equality of option keys
  number      -> numeric comparison after unit conversion (relative tolerance, default 2 %)
  expression  -> math-verify symbolic equivalence, then a numeric random-substitution fallback
Parts with gold kind equation/system/none are reported as judge_only and not scored here.
A missing or unparsable model answer counts as wrong (0 points) and is tallied separately.

Outputs per run: <run>/scores.jsonl (one row per part), <run>/score_summary.json.
Across runs: data/results/leaderboard.md + leaderboard.json.

Usage:
  python -X utf8 src/score_answers.py --run gpt-oss-120b__effort-low [--run ...]
  python -X utf8 src/score_answers.py --all-runs
  python -X utf8 src/score_answers.py --run <run> --show expression 20   # print mismatches for calibration
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import sympy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from item_schema import ExamItems  # noqa: E402
from validate_items import numeric_value  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ITEMS = ROOT / "data" / "items"
RUNS = ROOT / "data" / "results" / "runs"
SCORED_KINDS = ("choice", "number", "expression")

# ---------------------------------------------------------------- choice

def norm_choice(s: str) -> set[str]:
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    keys = [k.strip(" .()[]*`$\\") for k in re.split(r"[,;/]|\band\b|\bund\b|\s+", s) if k.strip(" .()[]*`$\\")]
    return {k.upper() for k in keys if len(k) <= 4}


def score_choice(gold: str, pred: str) -> tuple[bool, str]:
    g = {k.upper() for k in gold.split(",")}
    p = norm_choice(pred)
    if not p:
        return False, "pred_unparsable"
    return (p == g), ("symbolic" if p == g else "mismatch")

# ---------------------------------------------------------------- number + units

_PREFIX = {"Y": 1e24, "Z": 1e21, "E": 1e18, "P": 1e15, "T": 1e12, "G": 1e9, "M": 1e6, "k": 1e3, "h": 1e2, "da": 1e1,
           "d": 1e-1, "c": 1e-2, "m": 1e-3, "µ": 1e-6, "μ": 1e-6, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15, "a": 1e-18}
_UNIT = {"m": 1, "s": 1, "g": 1e-3, "J": 1, "N": 1, "W": 1, "Pa": 1, "Hz": 1, "V": 1, "A": 1, "T": 1, "K": 1, "C": 1,
         "mol": 1, "rad": 1, "sr": 1, "F": 1, "H": 1, "Ohm": 1, "Ω": 1, "Wb": 1, "cd": 1, "lm": 1, "lx": 1, "Bq": 1,
         "L": 1e-3, "l": 1e-3, "bar": 1e5, "atm": 101325, "eV": 1.602176634e-19, "min": 60, "h": 3600, "d": 86400,
         "yr": 3.15576e7, "a": 3.15576e7, "Å": 1e-10, "AA": 1e-10, "u": 1.66053907e-27, "Da": 1.66053907e-27,
         "deg": math.pi / 180, "°": math.pi / 180, "%": 1e-2, "t": 1e3, "ly": 9.4607e15, "pc": 3.0857e16, "au": 1.495978707e11,
         "cal": 4.184, "Wh": 3600, "cm": 1e-2, "km": 1e3, "kg": 1, "mm": 1e-3}


def _token_factor(tok: str) -> float | None:
    m = re.fullmatch(r"([^\^]+?)(?:\^?\{?(-?\d+)\}?)?", tok)
    if not m:
        return None
    base, power = m.group(1), int(m.group(2) or 1)
    if base in _UNIT:
        f = _UNIT[base]
    else:
        for pl in (2, 1):
            pre, rest = base[:pl], base[pl:]
            if pre in _PREFIX and rest in _UNIT and rest not in ("min", "h", "d", "bar", "atm", "%", "°", "deg"):
                f = _PREFIX[pre] * _UNIT[rest]
                break
        else:
            return None
    return f ** power


def unit_factor(unit: str | None) -> float | None:
    """Scale factor of a unit string to SI base units (dimension is NOT checked). None if unknown/empty."""
    if not unit:
        return None
    u = unit.replace("$", "")
    u = re.sub(r"\\(?:text|mathrm|mathit|rm|operatorname)\{([^}]*)\}", r"\1", u)
    u = re.sub(r"\\(?:,|;|!|quad|qquad| )|~|\{|\}", " ", u)
    u = u.replace("\\cdot", " ").replace("·", " ").replace("*", " ").replace("\\mu", "µ").replace("\\Omega", "Ω")
    u = u.replace("\\circ", "°").replace("^\\circ", "°").replace("°C", "K")  # offsets not handled; same scale
    u = re.sub(r"\\frac\s*\{?\s*([^{}]+?)\s*\}?\s*\{?\s*([^{}]+?)\s*\}?$", r"\1/\2", u)
    u = u.replace("\\", "").strip()
    if not u:
        return None
    num, _, den = u.partition("/")
    f = 1.0
    for part, sign in ((num, 1), (den, -1)):
        for tok in part.replace("^", "^").split():
            tf = _token_factor(tok)
            if tf is None:
                return None
            f *= tf ** sign
    return f


_NUM_RE = re.compile(r"""^\s*\$?\s*(?:\\approx|≈|~|=)?\s*
    ([-+−]?\s*\d+(?:[.,]\d+)?)          # mantissa
    (?:\s*(?:\\times|\\cdot|×|·|\*|x|e|E)\s*(?:10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?|([-+−]?\d+)))?  # exponent
    \s*\$?\s*(.*)$""", re.VERBOSE)


def parse_number(s: str) -> tuple[float | None, str | None]:
    """'2.2 cm' -> (2.2, 'cm'); '3.0 \\times 10^8 m/s' -> (3e8, 'm/s'); '1.5e3 J' -> (1500, 'J')."""
    s = normalise_text(s.strip())
    s = re.sub(r"\\boxed\{(.*)\}", r"\1", s)
    groups = re.findall(r"\$([^$]+)\$", s)
    if groups and _is_text(re.sub(r"\$[^$]+\$", " ", s)):
        s = groups[-1]  # prose with embedded numbers: take the last formula
    if "=" in s:
        s = _split_top(s, "=")[-1]  # 'v = <formula> = 5.66 m/s' -> last segment
    s = re.sub(r"\\(?:quad|qquad)(?![a-zA-Z])|\\[!,;:]", " ", s).strip()
    m = _NUM_RE.match(s)
    if not m:
        v = numeric_value(s.split("\\,")[0].split(" ")[0]) if s else None
        return (v, None)
    mant = float(m.group(1).replace("−", "-").replace(",", ".").replace(" ", ""))
    exp = m.group(2) or m.group(3)
    if exp:
        mant *= 10 ** int(exp.replace("−", "-"))
    unit = m.group(4).strip().strip("$").strip() or None
    if unit and re.match(r"^[,;(]", unit):  # trailing comment, not a unit
        unit = None
    return mant, unit


def score_number(gold_value: str, gold_unit: str | None, pred: str, tol: float) -> tuple[bool, str]:
    g = numeric_value(gold_value)
    pv, pu = parse_number(pred)
    if g is None:
        return False, "gold_unparsable"
    if pv is None:
        return False, "pred_unparsable"
    gf, pf = unit_factor(gold_unit), unit_factor(pu)
    unit_checked = gf is not None and pf is not None
    if unit_checked:
        g_si, p_si = g * gf, pv * pf
    else:
        g_si, p_si = g, pv
    # tolerance: relative tol, or half a unit in the gold's last printed digit if that is coarser
    digits = len(gold_value.strip().split("e")[0].split("\\")[0].replace(".", "").replace(",", "").lstrip("-0")) or 1
    coarse = 0.5 * 10 ** (math.floor(math.log10(abs(g))) - digits + 1) / abs(g) if g else 0
    rel = abs(p_si - g_si) / max(abs(g_si), 1e-300)
    ok = rel <= max(tol, coarse) or (g_si == 0 and abs(p_si) < 1e-9)
    if not ok and gf is not None and pu is None:
        # model gave a bare number: accept it if it matches the gold in SI units (e.g. 0.554 for 55.4 %)
        if abs(pv - g * gf) / max(abs(g * gf), 1e-300) <= max(tol, coarse):
            return True, "numeric_si_assumed"
    if ok:
        return True, "numeric" if unit_checked else "numeric_unit_unchecked"
    # same number but units ignored/unknown: flag so we can look at it
    if not unit_checked and gold_unit and pu and abs(pv - g) / max(abs(g), 1e-300) <= max(tol, coarse):
        return False, "unit_mismatch"
    return False, "mismatch"

# ---------------------------------------------------------------- expression

_MV_CONFIG = None


def _mv_parse(latex: str):
    """math-verify parse with its unit stripping OFF: with units=True a trailing variable such as the
    t in '\\omega t' or the m in 'k m' is deleted as if it were a unit (tonne, metre)."""
    global _MV_CONFIG
    from math_verify import parse
    if _MV_CONFIG is None:
        from math_verify.parser import LatexExtractionConfig, ExprExtractionConfig, NormalizationConfig
        _MV_CONFIG = [LatexExtractionConfig(normalization_config=NormalizationConfig(
            basic_latex=True, units=False, malformed_operators=True, nits=True, boxed="all", equations=False)),
            ExprExtractionConfig()]
    try:
        return parse(f"${latex}$", extraction_config=_MV_CONFIG, parsing_timeout=None)
    except Exception:
        return []


_UNIT_VEC = re.compile(r"\\(?:hat|vec|mathbf|boldsymbol|bm)\{e\}_(?:\{[^{}]*\}|\\[a-zA-Z]+|[a-zA-Z])"  # \hat{e}_x, \vec{e}_\phi
                       r"|\\hat\{(?:[a-zA-Z]|\\[a-zA-Z]+)\}"                                           # \hat{z}, \hat{\phi} (\vec{B} is a field, kept)
                       r"|\\(?:mathbf|boldsymbol|bm)\{e\}"                                               # \mathbf{e}
                       r"|(?<![a-zA-Z\\])e_(?:\{[^{}]*\}|\\[a-zA-Z]+|[xyzr])(?![a-zA-Z])")             # e_x, e_r, e_\phi
_DIFFERENTIAL = re.compile(r"(?:\\,|\\;|\s)*(?<![a-zA-Z\\])(?:\\mathrm\{d\}|d)(?:\\[a-zA-Z]+|[a-zA-Z])(?:\^\{?\d\}?)?\s*$")


def strip_vectors_and_differentials(s: str) -> str:
    """Drop unit vectors (direction is not checked by this scorer) and a trailing differential (dp, d\\omega)."""
    s = _UNIT_VEC.sub(" ", s)
    s = _DIFFERENTIAL.sub("", s)
    return s.strip()


def _mv_verify(gold, pred) -> bool:
    from math_verify import verify
    try:
        return bool(verify(gold, pred, timeout_seconds=None))
    except Exception:
        return False


def _sympy_expr(parsed):
    for p in parsed:
        if isinstance(p, sympy.Basic) and not isinstance(p, sympy.logic.boolalg.Boolean):
            return p
    return None


def numeric_equiv(a: sympy.Basic, b: sympy.Basic, trials: int = 6, rel: float = 1e-6) -> bool | None:
    """Random-substitution equality test. None if not applicable (different free symbols, non-numeric)."""
    # a bare 'e' symbol from e^{x} is Euler's number
    a = a.subs({s: sympy.E for s in a.free_symbols if str(s) == "e"})
    b = b.subs({s: sympy.E for s in b.free_symbols if str(s) == "e"})
    fa, fb = a.free_symbols, b.free_symbols
    if {str(s).lower() for s in fa} != {str(s).lower() for s in fb}:
        return None
    rng = random.Random(0)
    by_name = {}
    for s in fa | fb:
        by_name.setdefault(str(s).lower(), []).append(s)
    for _ in range(trials):
        vals = {}
        for name, syms in by_name.items():
            v = rng.uniform(0.5, 2.0)
            for s in syms:
                vals[s] = v
        try:
            va, vb = complex(a.subs(vals).evalf()), complex(b.subs(vals).evalf())
        except Exception:
            return None
        if any(math.isnan(x) or math.isinf(x) for x in (va.real, va.imag, vb.real, vb.imag)):
            return None
        if abs(va - vb) > rel * max(abs(va), abs(vb), 1e-12):
            return False
    return True


_UNI = {"×": r"\times ", "·": r"\cdot ", "≈": r"\approx ", "≤": r"\le ", "≥": r"\ge ", "≠": r"\ne ", "−": "-", "–": "-",
        "√": r"\sqrt", "π": r"\pi ", "∞": r"\infty ", "°": r"^\circ ", "ℏ": r"\hbar ", "ε": r"\varepsilon ", "ϵ": r"\epsilon ",
        "α": r"\alpha ", "β": r"\beta ", "γ": r"\gamma ", "δ": r"\delta ", "ζ": r"\zeta ", "η": r"\eta ", "θ": r"\theta ",
        "ϑ": r"\vartheta ", "κ": r"\kappa ", "λ": r"\lambda ", "μ": r"\mu ", "µ": r"\mu ", "ν": r"\nu ", "ξ": r"\xi ",
        "ρ": r"\rho ", "σ": r"\sigma ", "τ": r"\tau ", "φ": r"\varphi ", "ϕ": r"\phi ", "χ": r"\chi ", "ψ": r"\psi ",
        "ω": r"\omega ", "Γ": r"\Gamma ", "Δ": r"\Delta ", "Θ": r"\Theta ", "Λ": r"\Lambda ", "Σ": r"\Sigma ",
        "Φ": r"\Phi ", "Ψ": r"\Psi ", "Ω": r"\Omega "}
_SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")


def normalise_text(s: str) -> str:
    """Unicode maths -> LaTeX; drop display/delimiter commands and bold/vector decorations."""
    s = re.sub(r"[₀-₉₊₋]+", lambda m: "_{" + m.group(0).translate(_SUB) + "}", s)
    s = re.sub(r"[⁰-⁹⁺⁻]+", lambda m: "^{" + m.group(0).translate(_SUP) + "}", s)
    for k, v in _UNI.items():
        s = s.replace(k, v)
    s = re.sub(r"\\(?:displaystyle|textstyle|nonumber)\b", " ", s)
    s = re.sub(r"\\[\[\]()]", " ", s)  # \( \) \[ \] delimiters
    s = re.sub(r"\\(?:mathrm|mathit)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathbf|boldsymbol|vec|hat|bm)\{([^{}]{2,})\}", r"\1", s)  # \vec{B}_k -> B_k ; single-letter hats are unit vectors, kept for _UNIT_VEC
    s = re.sub(r"\\vec\{([^{}e])\}", r"\1", s)  # \vec{B} -> B (a vector quantity, not a unit vector)
    return s


def _strip_remarks(p: str) -> str:
    """Cut a trailing prose remark: top-level \\text{with ...}, \\text{where ...}, (\\text{i.e. } ...)."""
    depth, i = 0, 0
    while i < len(p):
        ch = p[i]
        if depth == 0 and p.startswith("\\text{", i):
            j = p.find("}", i)
            words = re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", p[i + 6:j if j > 0 else len(p)])
            if words:
                return p[:i].rstrip()
        if depth == 0 and ch == "(" and re.match(r"\(\s*\\text\{", p[i:]):
            return p[:i].rstrip()
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth -= 1
        i += 1
    return p


def _split_top(s: str, seps: str) -> list[str]:
    """Split on separator characters that are not inside {}, (), [] ."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "{([":
            depth += 1
        elif ch in "})]":
            depth = max(0, depth - 1)
        if depth == 0 and ch in seps:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    out.append("".join(cur))
    return [c.strip() for c in out if c.strip()]


def _is_text(c: str) -> bool:
    """A candidate that is mostly prose (e.g. 'Weg 2 faster for l/h > 1'), not a formula."""
    body = re.sub(r"\\text\{[^}]*\}", " ", c)
    body = re.sub(r"[_^]\{[^{}]*\}|[_^][a-zA-Z0-9]", " ", body)  # subscripts like Q_{cold} are not prose
    body = re.sub(r"\\[a-zA-Z]+", " ", body)
    words = re.findall(r"[A-Za-zÄÖÜäöüß]{3,}", body)
    return len(words) >= 2 or c.lstrip().startswith("\\text{")


def _tidy(c: str) -> str:
    c = re.sub(r"\\(?:bigl|bigr|Bigl|Bigr|biggl|biggr|big|Big|bigg|Bigg|left|right)\b", "", c)
    c = re.sub(r"(?<!\\sqrt)\[", "(", c)  # [ ] brackets as parentheses, but keep \sqrt[n]
    c = re.sub(r"(?<!\\sqrt\[\w)\]", ")", c)
    c = re.sub(r"\\(?:approx|simeq)\s*.*$", "", c)
    c = re.sub(r"\\tfrac|\\dfrac", r"\\frac", c)
    c = strip_vectors_and_differentials(c)
    c = re.sub(r"(?:\\[,;: ]|\s)*\\(?:text|mathrm)\{\s*[a-zA-Zµ°%/^0-9\s]{1,8}\}\s*$", "", c)  # trailing unit: \text{ m}, \mathrm{rad/s}
    c = re.sub(r"\\log(?![a-zA-Z])", r"\\ln", c)  # physics usage: log = natural log
    c = re.sub(r"\\exp\s*\(([^()]*(?:\([^()]*\)[^()]*)*)\)", r"e^{\1}", c)  # \exp(x) -> e^{x}
    c = re.sub(r"\\varepsilon|\\epsilon", r"\\epsilon", c)
    c = re.sub(r"\\vartheta", r"\\theta", c).replace("\\varphi", "\\phi").replace("\\varrho", "\\rho")
    # latex2sympy quirks: 'E' becomes symbol e and 'E_s' / 'e_r' do not parse at all; 'e' is Euler's number.
    # Rename consistently on both sides (equivalence is unaffected): E -> \Xi, subscripted e -> \Upsilon.
    c = re.sub(r"(?<![\\a-zA-Z])E(?![a-zA-Z])", r"\\Xi ", c)
    c = re.sub(r"(?<![\\a-zA-Z])e(?=_)", r"\\Upsilon ", c)
    c = re.sub(r"\\coth\s*\(([^()]*)\)|\\coth\s*\{([^{}]*)\}",
               lambda m: "\\frac{\\cosh(%s)}{\\sinh(%s)}" % ((m.group(1) or m.group(2),) * 2), c)
    return c.strip()


def expr_candidates(pred: str, gold_symbol: str | None) -> tuple[list[tuple[str | None, str]], str]:
    """Turn a model's final answer into candidate (name, expression) pairs.
    Handles 'x = a = b' chains (every right-hand side is a candidate for the same name), several results
    separated by ';', '\\\\', newlines or top-level commas, and prose remarks (dropped).
    Returns (candidates, note) with note in single | multi_named | multi_unnamed | multi_by_symbol."""
    s = normalise_text(pred.strip().strip("$").strip())
    # prose answer with embedded formulas ('Der Wirkungsgrad ist $\eta = ...$, da ...'): keep the formulas
    groups = re.findall(r"\$([^$]+)\$", s)
    if groups and _is_text(re.sub(r"\$[^$]+\$", " ", s)):
        s = " ; ".join(groups)
    s = re.sub(r"\\(?:quad|qquad)(?![a-zA-Z])|\\[!,;: ]", " ", s)
    pieces = []
    for p in _split_top(s.replace("\\\\", ";").replace("\n", ";"), ";"):
        sub = _split_top(p, ",")
        # commas separate items only if the pieces look like separate named results ('a = .., b = ..')
        if len(sub) > 1 and all("=" in x for x in sub):
            pieces += sub
        else:
            pieces.append(p)
    pieces = [_strip_remarks(p) for p in pieces if not _is_text(p)]
    pieces = [p for p in pieces if p]
    cands: list[tuple[str | None, str]] = []
    n_pieces = 0
    for p in pieces:
        segs = _split_top(p, "=") if "=" in p and not re.search(r"\\(?:le|ge|ne|neq|approx|leq|geq)\b|[<>]", p) else [p]
        if len(segs) > 1:
            name = re.sub(r"\\text|[\s{}\\]", "", segs[0]).lower()
            new = [(name, _tidy(x)) for x in segs[1:]]
        else:
            new = [(None, _tidy(segs[0]))]
        new = [(n, e) for n, e in new if e]
        if new:
            cands += new
            n_pieces += 1
    if not cands:
        return [], "empty"
    names = {n for n, _ in cands}
    if n_pieces == 1:
        note = "single"  # one quantity, possibly several equivalent forms from an equality chain
    elif None not in names and len(names) == n_pieces:
        note = "multi_named"  # several distinct named results
    else:
        note = "multi_unnamed"  # several alternatives for one quantity
    if gold_symbol and len(names) > 1:
        gs = re.sub(r"[\s{}\\]", "", gold_symbol).lower()
        by_sym = [(n, e) for n, e in cands if n == gs]
        if by_sym:
            cands, note = by_sym, "multi_by_symbol"
    return cands, note


def clean_expr(pred: str, gold_symbol: str | None) -> tuple[str, str]:
    cands, note = expr_candidates(pred, gold_symbol)
    return " ; ".join(e for _, e in cands), note


def _rel_positive(r) -> sympy.Basic | None:
    """Relational -> expression that is positive (or non-negative) when the relation holds."""
    if isinstance(r, (sympy.Gt, sympy.Ge)):
        return r.lhs - r.rhs
    if isinstance(r, (sympy.Lt, sympy.Le)):
        return r.rhs - r.lhs
    return None


def relation_equiv(gp, pp) -> bool | None:
    """Inequalities: same sign pattern on random positive samples (strictness ignored)."""
    gr = next((x for x in gp if isinstance(x, sympy.core.relational.Relational)), None)
    pr = next((x for x in pp if isinstance(x, sympy.core.relational.Relational)), None)
    if gr is None or pr is None:
        return None
    a, b = _rel_positive(gr), _rel_positive(pr)
    if a is None or b is None:
        return None
    if {str(s).lower() for s in a.free_symbols} != {str(s).lower() for s in b.free_symbols}:
        return None
    rng = random.Random(1)
    names = {}
    for s in a.free_symbols | b.free_symbols:
        names.setdefault(str(s).lower(), []).append(s)
    for _ in range(25):
        vals = {}
        for syms in names.values():
            v = rng.uniform(0.05, 5.0)
            for s in syms:
                vals[s] = v
        try:
            va, vb = float(a.subs(vals).evalf()), float(b.subs(vals).evalf())
        except Exception:
            return None
        if (va > 0) != (vb > 0):
            return False
    return True


def _equiv(gp, c: str) -> tuple[bool, str]:
    pp = _mv_parse(c)
    if not pp:
        return False, "pred_unparsable"
    if _mv_verify(gp, pp):
        return True, "symbolic"
    ga, pa = _sympy_expr(gp), _sympy_expr(pp)
    if ga is not None and pa is not None and numeric_equiv(ga, pa):
        return True, "numeric_subst"
    if relation_equiv(gp, pp):
        return True, "relation_sign"
    return False, "mismatch"


def score_expression(gold: str, gold_symbol: str | None, pred: str) -> tuple[bool, str]:
    cands, note = expr_candidates(pred, gold_symbol)
    if not cands:
        return False, "pred_unparsable"
    gp = _mv_parse(_tidy(normalise_text(gold)))
    if not gp:
        return False, "gold_unparsable"
    results = [(n, *_equiv(gp, e)) for n, e in cands]
    # gold written as 'expr \approx 1.38e-7' and the model gave the number: compare numerically
    m = re.search(r"\\approx\s*(.+)$", normalise_text(gold))
    if m and not any(r[1] for r in results):
        gv = numeric_value(m.group(1).strip())
        for n, e in cands:
            pv, _ = parse_number(e)
            if gv is not None and pv is not None and abs(pv - gv) <= 0.02 * abs(gv):
                results = [(n, True, "numeric_approx")]
                break
    parsable = [r for r in results if r[2] != "pred_unparsable"]
    if not parsable:
        return False, "pred_unparsable"
    hits = [r for r in parsable if r[1]]
    if note in ("single", "multi_by_symbol"):
        # one quantity (possibly as an equality chain): any equivalent form counts
        return (True, hits[0][2] + ("_chain" if len(parsable) > 1 else "")) if hits else (False, "mismatch")
    if note == "multi_named":
        # several distinct named results (e.g. two quantities asked): the gold is one of them
        return (True, hits[0][2] + "_named_multi") if hits else (False, "mismatch")
    # several unnamed alternatives for one quantity: all must be equivalent (no shotgun answers)
    if len(hits) == len(parsable):
        return True, hits[0][2] + "_multi"
    return False, "ambiguous_multi" if hits else "mismatch"

# ---------------------------------------------------------------- per-item timeout
# sympy can hang on a pathological expression and math-verify's own timeout needs POSIX signals,
# so each expression comparison runs in a worker process that is killed and respawned on timeout.
import multiprocessing as _mp

_POOL = None
EXPR_TIMEOUT = float(__import__("os").getenv("SCORE_EXPR_TIMEOUT", "20"))


def _pool():
    global _POOL
    if _POOL is None:
        _POOL = _mp.get_context("spawn").Pool(1)
    return _POOL


def score_expression_safe(gold: str, gold_symbol: str | None, pred: str) -> tuple[bool, str]:
    global _POOL
    try:
        return _pool().apply_async(score_expression, (gold, gold_symbol, pred)).get(timeout=EXPR_TIMEOUT)
    except _mp.TimeoutError:
        _POOL.terminate()
        _POOL = None
        return False, "timeout"
    except Exception as exc:  # worker crashed
        _POOL.terminate()
        _POOL = None
        return False, f"error:{type(exc).__name__}"


# ---------------------------------------------------------------- run

def score_run(run: str, tol: float) -> dict:
    run_dir = RUNS / run
    cfg = json.loads((run_dir / "run.json").read_text(encoding="utf-8")) if (run_dir / "run.json").exists() else {}
    rows = []
    n_problems = n_answered = 0
    for items_file in sorted(ITEMS.glob("*/*/items.json")):
        ex = ExamItems.model_validate(json.loads(items_file.read_text(encoding="utf-8")))
        ex_out = run_dir / items_file.parent.parent.name / items_file.parent.name
        if not ex_out.exists():
            continue
        for pr in ex.problems:
            pf = ex_out / f"problem_{pr.problem_id}.json"
            rec = json.loads(pf.read_text(encoding="utf-8")) if pf.exists() else {"status": "not_run", "answers": {}}
            n_problems += 1
            n_answered += rec.get("status") not in ("not_run", "error")
            for pt in pr.parts:
                g = pt.gold_answer
                pred = (rec.get("answers") or {}).get(pt.part_id)
                row = {"run": run, "exam_id": ex.exam_id, "course": ex.exam_id.split("/")[0], "professor": ex.professor,
                       "language": ex.language, "problem_id": pr.problem_id, "part_id": pt.part_id, "type": pt.type,
                       "kind": g.kind, "points": pt.points, "gold": g.value, "gold_symbol": g.symbol,
                       "gold_unit": g.unit, "pred": pred,
                       "run_status": rec.get("status"), "has_figure": bool(pt.figure_pages or pr.figure_pages)}
                if g.kind not in SCORED_KINDS:
                    row.update(scored=False, correct=None, how="judge_only")
                elif rec.get("status") in ("error", "not_run"):
                    row.update(scored=True, correct=False, how=rec.get("status"))
                elif not pred:
                    row.update(scored=True, correct=False, how="missing")
                elif g.kind == "choice":
                    ok, how = score_choice(g.value, pred)
                    row.update(scored=True, correct=ok, how=how)
                elif g.kind == "number":
                    ok, how = score_number(g.value, g.unit, pred, tol)
                    row.update(scored=True, correct=ok, how=how)
                else:
                    ok, how = score_expression_safe(g.value, g.symbol, pred)
                    row.update(scored=True, correct=ok, how=how)
                rows.append(row)
        print(f"  {run}: {items_file.parent.parent.name}/{items_file.parent.name} scored", flush=True)
    with (run_dir / "scores.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarise(run, cfg, rows)
    summary["problems_answered"] = f"{n_answered}/{n_problems}"
    summary["complete"] = n_answered == n_problems
    (run_dir / "score_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    return summary


def _agg(rows: list[dict]) -> dict:
    sc = [r for r in rows if r["scored"]]
    pts = sum(r["points"] for r in sc)
    got = sum(r["points"] for r in sc if r["correct"])
    return {"n": len(sc), "n_correct": sum(1 for r in sc if r["correct"]),
            "acc": round(sum(1 for r in sc if r["correct"]) / len(sc), 4) if sc else None,
            "points": pts, "points_got": got, "pct": round(100 * got / pts, 1) if pts else None,
            "n_missing": sum(1 for r in sc if r["how"] in ("missing", "error", "not_run", "empty")),
            "n_unparsable": sum(1 for r in sc if r["how"] == "pred_unparsable")}


def summarise(run: str, cfg: dict, rows: list[dict]) -> dict:
    out = {"run": run, "model": cfg.get("model"), "config": {k: cfg.get(k) for k in ("thinking", "reasoning_effort", "images", "max_tokens", "prompt_version")},
           "n_parts_total": len(rows), "n_judge_only": sum(1 for r in rows if not r["scored"]),
           "overall": _agg(rows), "by_kind": {}, "by_course": {}, "by_exam": {}, "by_figure": {}, "how": {}}
    for key, field in (("by_kind", "kind"), ("by_course", "course"), ("by_exam", "exam_id")):
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        out[key] = {k: _agg(v) for k, v in sorted(groups.items()) if any(x["scored"] for x in v)}
    for fig in (False, True):
        out["by_figure"]["with_figure" if fig else "no_figure"] = _agg([r for r in rows if r["has_figure"] == fig])
    hows = defaultdict(int)
    for r in rows:
        if r["scored"]:
            hows[r["how"]] += 1
    out["how"] = dict(sorted(hows.items()))
    pct = out["overall"]["pct"]
    out["overall"]["grade_linear"] = round(4 * round((1 + 5 * pct / 100), 2)) / 4 if pct is not None else None  # placeholder scale
    return out


def leaderboard(summaries: list[dict]) -> str:
    summaries = sorted(summaries, key=lambda s: -(s["overall"]["pct"] or 0))
    lines = ["# D-PHYS exact-match leaderboard (MC + expression + number items; judge-only items excluded)", "",
             "| run | model | points % | acc | MC acc | expr acc | num acc | missing | n scored | Physik I % | Physik II % | Physik III % | problems answered |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summaries:
        o, k, c = s["overall"], s["by_kind"], s["by_course"]
        f = lambda d, key="acc": ("-" if not d or d.get(key) is None else (f"{d[key]:.3f}" if key == "acc" else f"{d[key]}"))
        lines.append(f"| {s['run']} | {(s['model'] or '').split('/')[-1]} | {o['pct']} | {f(o)} | {f(k.get('choice'))} | "
                     f"{f(k.get('expression'))} | {f(k.get('number'))} | {o['n_missing'] + o['n_unparsable']} | {o['n']} | "
                     f"{f(c.get('PhysikI'), 'pct')} | {f(c.get('PhysikII'), 'pct')} | {f(c.get('PhysikIII'), 'pct')} | "
                     f"{s.get('problems_answered', '?')}{'' if s.get('complete') else ' (incomplete)'} |")
    lines += ["", "points % = share of available points on scored items; acc = item accuracy; missing = no parsable final answer (counted wrong).",
              "grade_linear in score_summary.json is 1 + 5·pct, a placeholder until real exam scales are known."]
    return "\n".join(lines)


def show_mismatches(run: str, kind: str, n: int) -> None:
    rows = [json.loads(l) for l in (RUNS / run / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["kind"] == kind and r["scored"] and not r["correct"]]
    for r in rows[:n]:
        print(f"{r['exam_id']} {r['part_id']} [{r['how']}]\n  gold: {r['gold']} {r['gold_unit'] or ''}\n  pred: {r['pred']}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=[])
    p.add_argument("--all-runs", action="store_true")
    p.add_argument("--tol", type=float, default=0.02, help="relative tolerance for numeric answers")
    p.add_argument("--show", nargs=2, metavar=("KIND", "N"), help="print N mismatches of KIND for the (single) run")
    a = p.parse_args()
    runs = sorted(d.name for d in RUNS.iterdir() if (d / "run.json").exists()) if a.all_runs else a.run
    if not runs:
        p.error("give --run or --all-runs")
    summaries = []
    for run in runs:
        s = score_run(run, a.tol)
        summaries.append(s)
        o = s["overall"]
        print(f"{run}: {o['pct']} % of points, acc {o['acc']} on {o['n']} items "
              f"(missing/unparsable {o['n_missing']}/{o['n_unparsable']}); by kind: "
              + ", ".join(f"{k} {v['acc']}" for k, v in s["by_kind"].items()))
        print("   how:", s["how"])
    if a.show:
        show_mismatches(runs[0], a.show[0], int(a.show[1]))
    # leaderboard over every scored run on disk
    all_s = [json.loads((d / "score_summary.json").read_text(encoding="utf-8"))
             for d in RUNS.iterdir() if (d / "score_summary.json").exists()]
    (ROOT / "data" / "results" / "leaderboard.md").write_text(leaderboard(all_s), encoding="utf-8")
    (ROOT / "data" / "results" / "leaderboard.json").write_text(json.dumps(all_s, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

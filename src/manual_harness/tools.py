"""Deterministic answer checks for the manual post-stage harnesses (no model, no files, no network).

A candidate calls `check_sheet(sheet)` on one free-response "check sheet" that the model extracted from its
own answer:

    {"final": "v = sqrt(2 g h)", "expr": "sqrt(2*g*h)", "symbols": {"g": "m/s**2", "h": "m"},
     "expected_unit": "m/s", "values": {"g": 9.81, "h": 2}, "claimed": 6.26}

and gets one result per check, each {"status": "pass" | "fail" | "n/a", "message": str}:

    parse       expr parses (SymPy syntax) and uses only declared symbols and known functions
    dimensions  the units of expr (from the declared symbol units) equal expected_unit
    numeric     expr evaluated with `values` equals `claimed` within 1 % (SI-consistent unit factors)
    finite      that value is finite and real

Only "fail" is evidence of an error. Anything the sheet does not support (no expr, undeclared symbol,
unknown unit, missing value, timeout) is "n/a", never "fail": a bad extraction must not flag a part.

This module is the one extra import that src/manual_harness/run.py allows candidates (lint exception,
stated in the README and in every run's candidate.json). Expressions are parsed by SymPy from a strict
character and identifier whitelist with no builtins, so no attribute access or calls outside the list.
"""
from __future__ import annotations

from fractions import Fraction
import keyword
import math
import re
import threading

import sympy
from sympy.parsing.sympy_parser import convert_xor, parse_expr, standard_transformations
from sympy.physics import units as u
from sympy.physics.units.systems.si import SI

PASS, FAIL, NA = "pass", "fail", "n/a"
REL_TOL = 0.01
TIMEOUT_SECONDS = 5.0
MAX_EXPR_CHARS = 400

FUNCTIONS = {"sqrt": sympy.sqrt, "sin": sympy.sin, "cos": sympy.cos, "tan": sympy.tan, "cot": sympy.cot,
             "asin": sympy.asin, "acos": sympy.acos, "atan": sympy.atan, "arcsin": sympy.asin,
             "arccos": sympy.acos, "arctan": sympy.atan, "sinh": sympy.sinh, "cosh": sympy.cosh,
             "tanh": sympy.tanh, "exp": sympy.exp, "log": sympy.log, "ln": sympy.log, "Abs": sympy.Abs,
             "abs": sympy.Abs}
CONSTANTS = {"pi": sympy.pi, "E": sympy.E}
TRANSCENDENTAL = (sympy.sin, sympy.cos, sympy.tan, sympy.cot, sympy.asin, sympy.acos, sympy.atan, sympy.sinh,
                  sympy.cosh, sympy.tanh, sympy.exp, sympy.log)

UNITS = {
    "m": u.meter, "km": u.kilometer, "cm": u.centimeter, "mm": u.millimeter, "um": u.micrometer,
    "nm": u.nanometer, "s": u.second, "ms": u.millisecond, "us": u.microsecond, "ns": u.nanosecond,
    "min": u.minute, "h": u.hour, "kg": u.kilogram, "g": u.gram, "K": u.kelvin, "A": u.ampere,
    "mol": u.mole, "cd": u.candela, "N": u.newton, "J": u.joule, "W": u.watt,
    "Pa": u.pascal, "bar": u.bar, "atm": u.atmosphere, "V": u.volt, "C": u.coulomb,
    "T": u.tesla, "Hz": u.hertz, "eV": u.electronvolt, "ohm": u.ohm, "Ohm": u.ohm, "F": u.farad,
    "H": u.henry, "Wb": u.weber, "L": u.liter, "rad": u.radian, "sr": u.steradian, "deg": u.degree,
}
_CHARS = re.compile(r"^[A-Za-z0-9_+\-*/^().,\s]*$")
_NUMBER = re.compile(r"(?<![A-Za-z_])\d+\.?\d*(?:[eE][+-]?\d+)?|(?<![A-Za-z_\d])\.\d+(?:[eE][+-]?\d+)?")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_SYMBOL_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,30}$")
_TRANSFORMS = standard_transformations + (convert_xor,)


def result(status: str, message: str = "") -> dict:
    return {"status": status, "message": message}


class SheetError(ValueError):
    """The sheet cannot support a check (gives n/a, not fail)."""


class DimensionError(ValueError):
    """The expression is dimensionally inconsistent (gives fail)."""


# -- parsing ------------------------------------------------------------------------------------
def _safe_parse(text: str, names: dict) -> sympy.Expr:
    """Parse `text` with only `names` (plus numbers and operators) visible; raises SheetError."""
    if not isinstance(text, str) or not text.strip():
        raise SheetError("empty expression")
    if len(text) > MAX_EXPR_CHARS:
        raise SheetError("expression too long")
    if not _CHARS.match(text) or "__" in text:
        raise SheetError("expression has characters outside the whitelist")
    if re.search(r"\d{16,}", text):
        raise SheetError("number with too many digits")
    unknown = sorted({w for w in _IDENT.findall(_NUMBER.sub(" ", text)) if w not in names})
    if unknown:
        raise SheetError(f"undeclared names {unknown[:5]}")
    options = dict(local_dict=dict(names), global_dict={"__builtins__": {}, **_SYMPY_CORE}, transformations=_TRANSFORMS)
    try:
        # Unevaluated first: a power such as 9**9**9 is computed in C while holding the GIL, which no thread
        # timeout can interrupt. Only a tree with small exponents is evaluated.
        raw = parse_expr(text, evaluate=False, **options)
        if not isinstance(raw, sympy.Basic):
            raise SheetError("not an expression")
        _check_powers(raw)
        value = parse_expr(text, evaluate=True, **options)
    except SheetError:
        raise
    except Exception as exc:  # SyntaxError, TypeError, TokenError ...
        raise SheetError(f"does not parse ({type(exc).__name__})") from None
    if not isinstance(value, sympy.Expr):
        raise SheetError("not an expression")
    return value


MAX_EXPONENT = 64


def _check_powers(node: sympy.Basic) -> None:
    """Post-order over an unevaluated tree: every numeric exponent has |value| <= MAX_EXPONENT. Inner
    exponents are checked before an outer one is evaluated, so evaluating it stays cheap."""
    for arg in node.args:
        _check_powers(arg)
    if isinstance(node, sympy.Pow) and node.exp.is_number:
        try:
            size = abs(complex(sympy.N(node.exp, 15)))
        except Exception:
            raise SheetError("exponent cannot be evaluated") from None
        if not size <= MAX_EXPONENT:
            raise SheetError(f"exponent larger than {MAX_EXPONENT}")


# parse_expr's generated code refers to these SymPy constructors by name.
_SYMPY_CORE = {"Integer": sympy.Integer, "Float": sympy.Float, "Rational": sympy.Rational, "Symbol": sympy.Symbol,
               "Add": sympy.Add, "Mul": sympy.Mul, "Pow": sympy.Pow}


def parse_unit(text) -> tuple[sympy.Expr, dict]:
    """A unit string ("m/s**2", "1") → (SI-consistent scale factor, {base dimension: exponent})."""
    if text is None or (isinstance(text, str) and text.strip() in {"", "1", "-", "dimensionless"}):
        return sympy.Integer(1), {}
    if isinstance(text, (int, float)):
        return sympy.Integer(1), {}
    expr = _safe_parse(str(text).replace("Ω", "ohm").replace("°", "deg"), UNITS)
    try:
        factor, dimension = SI._collect_factor_and_dimension(expr)
        deps = SI.get_dimension_system().get_dimensional_dependencies(dimension)
    except Exception as exc:
        raise SheetError(f"unit '{text}' not understood ({type(exc).__name__})") from None
    # Keyed by the bare name (length, mass, ...): SymPy spells the same base dimension Dimension(length) or
    # Dimension(length, L) depending on the unit it came from.
    return factor, {str(k.name): Fraction(str(v)) for k, v in deps.items() if v != 0}


def _number(value):
    if isinstance(value, bool):
        raise SheetError("not a number")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.strip().replace(" ", ""))
        except ValueError:
            raise SheetError(f"not a number: {value[:30]!r}") from None
    else:
        raise SheetError("not a number")
    if not math.isfinite(number):
        raise SheetError("not a finite number")
    return number


# -- dimensions ---------------------------------------------------------------------------------
def _mul(a: dict, b: dict, sign: int = 1) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, Fraction(0)) + sign * v
    return {k: v for k, v in out.items() if v != 0}


def _scale(a: dict, p: Fraction) -> dict:
    return {k: v * p for k, v in a.items() if v * p != 0}


def _show(d: dict) -> str:
    return "dimensionless" if not d else "*".join(f"{k}^{v}" if v != 1 else k for k, v in sorted(d.items()))


def dimension(expr: sympy.Expr, dims: dict[sympy.Symbol, dict]) -> dict:
    """{base dimension: exponent} of expr; raises DimensionError on an inconsistent sum, a non-dimensionless
    function argument or exponent, and SheetError where the dimension cannot be decided."""
    if isinstance(expr, sympy.Symbol):
        if expr not in dims:
            raise SheetError(f"no unit declared for {expr}")
        return dims[expr]
    if expr.is_number:
        return {}
    if isinstance(expr, sympy.Add):
        found = [dimension(a, dims) for a in expr.args]
        if any(d != found[0] for d in found[1:]):
            raise DimensionError("sum of terms with different units: " + " + ".join(_show(d) for d in found))
        return found[0]
    if isinstance(expr, sympy.Mul):
        out = {}
        for a in expr.args:
            out = _mul(out, dimension(a, dims))
        return out
    if isinstance(expr, sympy.Pow):
        base = dimension(expr.base, dims)
        if dimension(expr.exp, dims):
            raise DimensionError("exponent is not dimensionless")
        if not base:
            return {}
        if not expr.exp.is_Rational:
            raise DimensionError(f"non-rational power of a quantity with units ({_show(base)})")
        return _scale(base, Fraction(int(expr.exp.p), int(expr.exp.q)))
    if isinstance(expr, sympy.Abs):
        return dimension(expr.args[0], dims)
    if isinstance(expr, TRANSCENDENTAL):
        for a in expr.args:
            d = dimension(a, dims)
            if d:
                raise DimensionError(f"{type(expr).__name__} of a quantity with units ({_show(d)})")
        return {}
    raise SheetError(f"cannot decide the units of {type(expr).__name__}")


# -- the checks ---------------------------------------------------------------------------------
def _checks(sheet: dict) -> dict:
    out = {"parse": result(NA, "no expression"), "dimensions": result(NA, "not checked"),
           "numeric": result(NA, "not checked"), "finite": result(NA, "not checked")}
    if not isinstance(sheet, dict):
        out["parse"] = result(NA, "no check sheet")
        return out
    raw_symbols = sheet.get("symbols") if isinstance(sheet.get("symbols"), dict) else {}
    symbols, alias, text = {}, {}, sheet.get("expr")
    for name in raw_symbols:
        if isinstance(name, str) and _SYMBOL_NAME.match(name):
            safe = name + "_" if keyword.iskeyword(name) else name  # lambda is a physics symbol, not Python
            symbols[safe], alias[safe] = sympy.Symbol(safe, real=True), name
            if safe != name and isinstance(text, str):
                text = re.sub(rf"\b{name}\b", safe, text)
    names = {**FUNCTIONS, **CONSTANTS, **symbols}  # declared symbols win over pi and E
    try:
        expr = _safe_parse(text, names)
    except SheetError as exc:
        out["parse"] = result(NA, str(exc))
        return out
    out["parse"] = result(PASS, f"parsed: {sympy.sstr(expr)[:200]}")

    # Units of every free symbol, and of the expected result.
    units_ok, dims, factors = True, {}, {}
    try:
        for name, sym in symbols.items():
            if sym in expr.free_symbols:
                factors[sym], dims[sym] = parse_unit(raw_symbols[alias[name]])
        expected_factor, expected_dims = parse_unit(sheet.get("expected_unit"))
        if "expected_unit" not in sheet:
            raise SheetError("no expected unit")
    except SheetError as exc:
        units_ok = False
        out["dimensions"] = result(NA, str(exc))
    if units_ok:
        try:
            got = dimension(expr, dims)
            if got == expected_dims:
                out["dimensions"] = result(PASS, f"units {_show(got)} as expected")
            else:
                out["dimensions"] = result(FAIL, f"the result has units {_show(got)}, but {sheet.get('expected_unit')!r} "
                                                 f"({_show(expected_dims)}) was expected")
        except DimensionError as exc:
            out["dimensions"] = result(FAIL, str(exc))
        except SheetError as exc:
            out["dimensions"] = result(NA, str(exc))
    if out["dimensions"]["status"] == FAIL:
        out["numeric"] = result(NA, "skipped: units inconsistent")
        return out

    # Numeric recomputation with SI-consistent factors (plain numbers if the units are not usable).
    raw_values = sheet.get("values") if isinstance(sheet.get("values"), dict) else {}
    if sheet.get("claimed") in (None, ""):
        out["numeric"] = result(NA, "no claimed value")
        claimed = None
    else:
        try:
            claimed = _number(sheet.get("claimed"))
        except SheetError as exc:
            out["numeric"] = result(NA, f"claimed: {exc}")
            claimed = None
    substitutions = {}
    try:
        for sym in expr.free_symbols:
            original = alias.get(sym.name, sym.name)
            if original not in raw_values:
                raise SheetError(f"no value for {original}")
            scale = factors.get(sym, 1) if units_ok else 1
            substitutions[sym] = sympy.Float(_number(raw_values[original])) * scale
    except SheetError as exc:
        out["numeric"] = result(NA, str(exc)) if claimed is not None else out["numeric"]
        return out
    try:
        value = sympy.N(expr.subs(substitutions), 15)
    except Exception as exc:
        out["finite"] = result(NA, f"evaluation failed ({type(exc).__name__})")
        return out
    if value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo):
        out["finite"] = result(FAIL, "the result is infinite or undefined for the given values")
        return out
    real, imag = (float(x) for x in value.as_real_imag())
    if abs(imag) > 1e-9 * max(1.0, abs(real)):
        out["finite"] = result(FAIL, f"the result is complex for the given values ({real:.4g} + {imag:.4g} i)")
        return out
    out["finite"] = result(PASS, "finite and real")
    if claimed is not None:
        reference = claimed * float(expected_factor if units_ok else 1)
        recomputed = real / float(expected_factor if units_ok else 1)
        if math.isclose(real, reference, rel_tol=REL_TOL, abs_tol=1e-12):
            out["numeric"] = result(PASS, f"recomputed {recomputed:.4g}, claimed {claimed:.4g}")
        else:
            out["numeric"] = result(FAIL, f"the expression gives {recomputed:.4g} {sheet.get('expected_unit') or ''}"
                                          f" for the stated values, but the answer claims {claimed:.4g}".strip())
    return out


def check_sheet(sheet: dict, timeout: float = TIMEOUT_SECONDS) -> dict:
    """All checks for one sheet; never raises. A check that runs past `timeout` gives n/a."""
    box: dict = {}

    def work():
        try:
            box["value"] = _checks(sheet)
        except Exception as exc:  # a SymPy corner case must not break the harness
            box["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(timeout)
    if "value" in box:
        return box["value"]
    message = box.get("error", f"timed out after {timeout:g} s")
    return {k: result(NA, message) for k in ("parse", "dimensions", "numeric", "finite")}


def failures(checks: dict) -> list[str]:
    """Messages of the failed checks, for feedback prompts."""
    return [f"{name}: {r['message']}" for name, r in checks.items() if r["status"] == FAIL]


def regressions(before: dict, after: dict) -> list[str]:
    """Checks that passed before and fail after (the guard reverts such a revision)."""
    return [name for name, r in after.items() if r["status"] == FAIL and before.get(name, {}).get("status") == PASS]


def check_complete(parts: list[dict], answers: list[dict]) -> dict:
    """Per part: an answer is present, and a multiple-choice answer is a valid label list."""
    by_id = {a["question_id"]: a for a in answers}
    out = {}
    for part in parts:
        answer = by_id.get(part["question_id"])
        if answer is None or not str(answer.get("answer", "")).strip():
            out[part["question_id"]] = result(FAIL, "no answer")
        elif part["type"] == "multiple_choice" and not re.fullmatch(r"[a-z0-9]+(?:,[a-z0-9]+)*", answer["answer"]):
            out[part["question_id"]] = result(FAIL, "not a valid option label list")
        else:
            out[part["question_id"]] = result(PASS, "answered")
    return out

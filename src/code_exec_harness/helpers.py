"""Helpers preloaded into every sandboxed code run (the model sees them as globals).

This file is executed inside the sandbox before the model's code, so it imports nothing from the repository.
The prompt lists these names (answer.CODE_NOTE); keep the two in step. Its sha256 is recorded in every run.

    sp, sympy          SymPy (sp.symbols, sp.solve, sp.integrate, sp.dsolve, sp.Matrix, sp.series, ...)
    math, Fraction     standard library
    u                  units: u.m, u.s, u.kg, u.N, u.J, u.eV, u.km, u.cm, u.mm, u.nm, u.h, u.K, u.V, u.T ...
    const              physical constants with units: const.g, const.c, const.h, const.hbar, const.e, const.m_e,
                       const.m_p, const.k_B, const.N_A, const.R, const.eps0, const.mu0, const.G, const.sigma_SB
    to_unit(q, unit)   float value of quantity q in `unit`, e.g. to_unit(sp.sqrt(2*const.g*2*u.m), u.m/u.s)
    dims(q)            the dimension of quantity q, e.g. dims(u.N*u.m) -> 'length**2*mass/time**2'
    num(x, digits=6)   x rounded to `digits` significant digits as a float
    nsolve             sp.nsolve (numeric root from a starting point)
"""
from fractions import Fraction
import math

import sympy
import sympy as sp
from sympy.physics import units as _u
from sympy.physics.units import convert_to as _convert_to
from sympy.physics.units.systems.si import SI as _SI


class _Namespace:
    def __init__(self, **values):
        self.__dict__.update(values)

    def __repr__(self):
        return "{" + ", ".join(sorted(self.__dict__)) + "}"


u = _Namespace(
    m=_u.meter, km=_u.kilometer, cm=_u.centimeter, mm=_u.millimeter, um=_u.micrometer, nm=_u.nanometer,
    s=_u.second, ms=_u.millisecond, us=_u.microsecond, ns=_u.nanosecond, min=_u.minute, h=_u.hour,
    kg=_u.kilogram, g=_u.gram, K=_u.kelvin, A=_u.ampere, mol=_u.mole, cd=_u.candela,
    N=_u.newton, J=_u.joule, W=_u.watt, Pa=_u.pascal, bar=_u.bar, atm=_u.atmosphere,
    V=_u.volt, C=_u.coulomb, T=_u.tesla, Hz=_u.hertz, eV=_u.electronvolt, ohm=_u.ohm, F=_u.farad,
    H=_u.henry, Wb=_u.weber, L=_u.liter, rad=_u.radian, sr=_u.steradian, deg=_u.degree,
)

# CODATA 2018 values (exact where SI defines them).
const = _Namespace(
    g=sp.Float("9.81") * u.m / u.s**2,
    c=299792458 * u.m / u.s,
    h=sp.Float("6.62607015e-34") * u.J * u.s,
    hbar=sp.Float("6.62607015e-34") / (2 * sp.pi) * u.J * u.s,
    e=sp.Float("1.602176634e-19") * u.C,
    m_e=sp.Float("9.1093837015e-31") * u.kg,
    m_p=sp.Float("1.67262192369e-27") * u.kg,
    k_B=sp.Float("1.380649e-23") * u.J / u.K,
    N_A=sp.Float("6.02214076e23") / u.mol,
    R=sp.Float("8.314462618") * u.J / (u.mol * u.K),
    eps0=sp.Float("8.8541878128e-12") * u.C**2 / (u.N * u.m**2),
    mu0=sp.Float("1.25663706212e-6") * u.N / u.A**2,
    G=sp.Float("6.67430e-11") * u.m**3 / (u.kg * u.s**2),
    sigma_SB=sp.Float("5.670374419e-8") * u.W / (u.m**2 * u.K**4),
)


def to_unit(quantity, unit) -> float:
    """The value of `quantity` expressed in `unit`; raises ValueError if the dimensions differ."""
    converted = _convert_to(quantity, unit)
    value = sp.simplify(converted / unit)
    if value.free_symbols or value.atoms(_u.Quantity):
        raise ValueError(f"cannot express {quantity} in {unit}: dimensions differ ({dims(quantity)} vs {dims(unit)})")
    return float(sp.N(value))


def dims(quantity) -> str:
    """The dimension of `quantity` in base dimensions, e.g. 'length/time'."""
    _, dimension = _SI._collect_factor_and_dimension(quantity)
    deps = _SI.get_dimension_system().get_dimensional_dependencies(dimension)
    if not deps:
        return "dimensionless"
    return str(sp.Mul(*[sp.Symbol(str(k.name)) ** v for k, v in deps.items()]))


def num(x, digits: int = 6) -> float:
    """x as a float rounded to `digits` significant digits."""
    value = float(sp.N(x))
    return float(f"{value:.{digits}g}")


nsolve = sp.nsolve

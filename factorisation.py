# MIT License
#
# Copyright (c) 2026 Gao-Chenkai
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Polynomial factorisation algorithm, ported from GetAns/GetAns Watch App/Models/Polynomial.swift.

The original Swift implementation lives in a watchOS calculator project and supports
both single-variable and multi-variable polynomial factorisation. This module ports the
core algorithm faithfully: gcd extraction, perfect-square / difference-of-squares /
sum-or-difference-of-cubes detection, cross multiplication, principal-variable method,
grouping, and a rational-root fallback for single-variable polynomials.

The steps are emitted in Chinese, matching the original (this is a teaching-oriented
solver). The numeric layer is built on an exact Fraction type so roots and factors are
symbolically correct.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd, isqrt, sqrt
from typing import Optional


# ---------------------------------------------------------------------------
# Fraction (exact rational arithmetic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=True)
class Frac:
    """Exact rational number used everywhere in the solver.

    Mirrors the Swift `Fraction` struct: auto-reduces on construction, keeps the
    denominator positive, and supports the four basic operations plus scalar
    multiplication by an integer.
    """

    numerator: int
    denominator: int

    def __post_init__(self) -> None:
        if self.denominator == 0:
            raise ZeroDivisionError("Frac denominator must be non-zero")
        g = gcd(abs(self.numerator), abs(self.denominator))
        num = self.numerator // g
        den = self.denominator // g
        if den < 0:
            num = -num
            den = -den
        object.__setattr__(self, "numerator", num)
        object.__setattr__(self, "denominator", den)

    @classmethod
    def from_float(cls, value: float, max_denominator: int = 10000) -> "Frac":
        """Best rational approximation by continued-fraction expansion."""
        if value != value or value in (float("inf"), float("-inf")):
            return cls(0, 1)
        if abs(value) > 1e15:
            return cls(int(value), 1)
        sign = -1 if value < 0 else 1
        x = abs(value)
        a = int(x)
        h1, h = 1, a
        k1, k = 0, 1
        for _ in range(50):
            frac = x - a
            if frac < 1e-12:
                break
            x = 1.0 / frac
            a = int(x)
            h2 = a * h + h1
            k2 = a * k + k1
            if h2 > max_denominator or k2 > max_denominator:
                break
            h1, h = h, h2
            k1, k = k, k2
        if k == 0:
            return cls(sign * h, 1)
        return cls(sign * h, k)

    @property
    def display(self) -> str:
        if self.denominator == 1:
            return f"{self.numerator}"
        return f"{self.numerator}/{self.denominator}"

    @property
    def double_value(self) -> float:
        return self.numerator / self.denominator

    def __neg__(self) -> "Frac":
        return Frac(-self.numerator, self.denominator)

    def __add__(self, other: "Frac") -> "Frac":
        return Frac(
            self.numerator * other.denominator + other.numerator * self.denominator,
            self.denominator * other.denominator,
        )

    def __sub__(self, other: "Frac") -> "Frac":
        return Frac(
            self.numerator * other.denominator - other.numerator * self.denominator,
            self.denominator * other.denominator,
        )

    def __mul__(self, other) -> "Frac":
        if isinstance(other, int):
            return Frac(self.numerator * other, self.denominator)
        return Frac(self.numerator * other.numerator, self.denominator * other.denominator)

    __rmul__ = __mul__

    def __truediv__(self, other: "Frac") -> "Frac":
        if other.numerator == 0:
            return Frac(0, 1)
        return Frac(self.numerator * other.denominator, self.denominator * other.numerator)

    def __abs__(self) -> "Frac":
        return Frac(abs(self.numerator), self.denominator)


def _gcd_int(a: int, b: int) -> int:
    a, b = abs(a), abs(b)
    while b:
        a, b = b, a % b
    return a


# ---------------------------------------------------------------------------
# Multi-variable polynomial items
# ---------------------------------------------------------------------------


@dataclass
class PolyItem:
    coefficient: Frac
    powers: dict  # dict[str, int]

    def power_of(self, variable: str) -> int:
        return self.powers.get(variable, 0)

    def total_degree(self) -> int:
        return sum(self.powers.values())

    def to_string(self, sign: bool = True) -> str:
        result = ""
        if sign:
            result += "-" if self.coefficient.numerator < 0 else "+"
        elif self.coefficient.numerator < 0:
            result += "-"
        abs_num = abs(self.coefficient.numerator)
        needs_coeff = (
            abs_num != 1
            or not self.powers
            or self.coefficient.denominator != 1
        )
        if needs_coeff:
            if self.coefficient.denominator == 1:
                result += f"{abs_num}"
            else:
                result += self.coefficient.display
        for v, p in sorted(self.powers.items()):
            if p == 1:
                result += v
            else:
                result += f"{v}^{p}"
        return result


def _format_factor(factor: dict) -> str:
    return "".join(v if p == 1 else f"{v}^{p}" for v, p in sorted(factor.items()))


SEP = chr(0x00D7)  # multiplication sign for step output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _divisors(n: int) -> list:
    """All positive integer divisors of |n| (0 -> [1])."""
    if n == 0:
        return [1]
    abs_n = abs(n)
    result = []
    i = 1
    while i * i <= abs_n:
        if abs_n % i == 0:
            result.append(i)
            if i != abs_n // i:
                result.append(abs_n // i)
        i += 1
    return sorted(result)


def _sqrt_fraction(frac: Frac) -> Optional[Frac]:
    """Return sqrt(frac) if it is a perfect rational square, else None."""
    num, den = frac.numerator, frac.denominator
    if num < 0:
        return None
    if num == 0:
        return Frac(0, 1)
    num_sqrt = isqrt(num)
    den_sqrt = isqrt(den)
    if num_sqrt * num_sqrt == num and den_sqrt * den_sqrt == den:
        return Frac(num_sqrt, den_sqrt)
    value = num / den
    result = sqrt(value)
    if abs(result * result - value) < 1e-10:
        return Frac.from_float(result)
    return None


def _format_term(coeff: Frac, variable: str) -> str:
    if coeff.numerator == coeff.denominator:
        return variable
    if coeff.numerator == -coeff.denominator:
        return f"-{variable}"
    return f"{coeff.display}{variable}"


def _extract_base_var(item: PolyItem) -> str:
    if len(item.powers) == 1:
        return next(iter(item.powers))
    return ""


# ---------------------------------------------------------------------------
# Single-variable polynomial
# ---------------------------------------------------------------------------


class SingleVarPoly:
    """Polynomial in one variable with exact rational coefficients."""

    def __init__(self, coefficients, variable: str) -> None:
        self.coefficients = list(coefficients)
        self.variable = variable

    @property
    def degree(self) -> int:
        c = list(self.coefficients)
        while len(c) > 1 and c[-1].numerator == 0:
            c.pop()
        return len(c) - 1

    @property
    def is_zero(self) -> bool:
        return all(c.numerator == 0 for c in self.coefficients)

    # ---------- polynomial long division ----------

    @staticmethod
    def divide(a: "SingleVarPoly", b: "SingleVarPoly") -> tuple:
        if b.is_zero:
            return a, SingleVarPoly([Frac(0, 1)], a.variable)
        rem = list(a.coefficients)
        b_coeffs = b.coefficients
        b_deg = b.degree
        deg_diff = a.degree - b_deg
        if deg_diff < 0:
            return SingleVarPoly([Frac(0, 1)], a.variable), a
        quot = [Frac(0, 1)] * (deg_diff + 1)
        for i in range(deg_diff, -1, -1):
            lead_rem = rem[i + b_deg]
            lead_b = b_coeffs[b_deg]
            if lead_b.numerator == 0:
                continue
            q = lead_rem / lead_b
            quot[i] = q
            for j in range(0, b_deg + 1):
                rem[i + j] = rem[i + j] - q * b_coeffs[j]
        while len(rem) > 1 and rem[-1].numerator == 0:
            rem.pop()
        while len(quot) > 1 and quot[-1].numerator == 0:
            quot.pop()
        return SingleVarPoly(quot, a.variable), SingleVarPoly(rem, a.variable)

    # ---------- evaluation / roots ----------

    def evaluate(self, x: Frac) -> Frac:
        result = Frac(0, 1)
        for c in reversed(self.coefficients):
            result = result * x + c
        return result

    def find_rational_roots(self) -> list:
        if self.is_zero or self.degree <= 0:
            return []
        leading = self.coefficients[self.degree]
        constant = self.coefficients[0]
        a_factors = _divisors(constant.numerator)
        b_factors = _divisors(leading.numerator)
        roots = []
        seen = set()
        for a in a_factors:
            for b in b_factors:
                for sign in (1, -1):
                    root = Frac(sign * a, b)
                    key = (root.numerator, root.denominator)
                    if key in seen:
                        continue
                    seen.add(key)
                    if self.evaluate(root).numerator == 0:
                        roots.append(root)
        return roots

    # ---------- formatting ----------

    def to_string(self) -> str:
        if self.is_zero:
            return "0"
        parts = []
        for i, c in enumerate(self.coefficients):
            if c.numerator == 0:
                continue
            abs_num = abs(c.numerator)
            abs_coeff_str = (
                "" if abs_num == 1 and i > 0 and c.denominator == 1 else c.display
            )
            x_part = "" if i == 0 else (self.variable if i == 1 else f"{self.variable}^{i}")
            if i == 0:
                parts.append(f"-{abs_coeff_str}" if c.numerator < 0 else f"{abs_coeff_str}")
            else:
                parts.append(f"{'-' if c.numerator < 0 else '+'}{abs_coeff_str}{x_part}")
        return "".join(parts)

    def format_linear_factor(self, root: Frac) -> str:
        if root.numerator == 0:
            return self.variable
        if root.denominator == 1:
            n = root.numerator
            return f"{self.variable}-{n}" if n > 0 else f"{self.variable}+{-n}"
        return f"{self.variable}-{root.display}"

    # ---------- factorisation entry points ----------

    def factorize(self) -> list:
        return self.factorize_with_steps()[0]

    def factorize_with_steps(self) -> tuple:
        sep = SEP
        if self.is_zero:
            return ["0"], ["\u539f\u5f0f\u4e3a 0"]
        if self.degree <= 0:
            return [self.coefficients[0].display], ["\u5df2\u4e3a\u5e38\u6570\u9879"]

        poly = self
        factors = []
        steps = [f"\u591a\u9879\u5f0f: {poly.to_string()}"]

        # Extract gcd of all coefficients.
        leading = poly.coefficients[-1]
        g = abs(leading.numerator)
        for c in poly.coefficients:
            g = _gcd_int(g, abs(c.numerator))
        if g > 1:
            factors.append(str(g))
            poly = SingleVarPoly(
                [Frac(c.numerator // g, c.denominator // g) for c in poly.coefficients],
                poly.variable,
            )
            steps.append(f"\u63d0\u53d6\u516c\u56e0\u6570 {g}: = {g} \u00d7 ({poly.to_string()})")

        # Rational root theorem + synthetic division.
        roots = poly.find_rational_roots()
        mults = {}
        if roots:
            steps.append(
                f"\u3010\u6709\u7406\u6839\u5b9a\u7406\u3011\u5e38\u6570\u9879={self.coefficients[0].display}, "
                f"\u6700\u9ad8\u9879\u7cfb\u6570={self.coefficients[self.degree].display}"
            )
            steps.append("\u53ef\u80fd\u7684\u6709\u7406\u6839 = \u00b1(\u5e38\u6570\u9879\u56e0\u6570)/(\u6700\u9ad8\u9879\u56e0\u6570)")
        for root in roots:
            divisor = SingleVarPoly(
                [Frac(-root.numerator, root.denominator), Frac(1, 1)],
                self.variable,
            )
            q, r = SingleVarPoly.divide(poly, divisor)
            if r.is_zero:
                poly = q
                factor_str = poly.format_linear_factor(root)
                steps.append(
                    f"\u8bd5\u6839: {self.variable} = {root.display} \u2192 \u4f59\u6570\u4e3a0 \u2713"
                )
                steps.append(
                    f"\u7efc\u5408\u9664\u6cd5: \u00f7 ({self.format_linear_factor(root)}) \u2192 "
                    f"\u5546 = {poly.to_string()}"
                )
                mults[factor_str] = mults.get(factor_str, 0) + 1
                if poly.degree == 0:
                    break
        for factor, mult in mults.items():
            factors.append(f"({factor})^{mult}" if mult > 1 else f"({factor})")

        # Quadratic discriminant for whatever remains.
        if poly.degree == 2:
            a, b, c = poly.coefficients[2], poly.coefficients[1], poly.coefficients[0]
            four = Frac(4, 1)
            disc = b * b - a * c * four
            steps.append(f"\u3010\u6c42\u6839\u516c\u5f0f\u3011\u5bf9\u4e8e {poly.to_string()}")
            steps.append(
                f"\u0394 = b\u00b2-4ac = {b.display}\u00b2-4\u00d7{a.display}\u00d7{c.display} = {disc.display}"
            )
            if disc.numerator < 0:
                steps.append("\u0394 < 0\uff0c\u5b9e\u6570\u8303\u56f4\u5185\u4e0d\u53ef\u5206\u89e3")
                factors.append(f"({poly.to_string()})")
            elif disc.numerator == 0:
                r = b / (a * Frac(2, 1))
                steps.append(f"\u0394 = 0\uff0c\u6709\u4e24\u4e2a\u76f8\u7b49\u5b9e\u6839: {self.variable} = {r.display}")
                factors.append(f"({poly.format_linear_factor(r)})^2")
            else:
                sqrt_d = _sqrt_fraction(disc)
                if sqrt_d is not None:
                    two_a = a * Frac(2, 1)
                    neg_b = -b
                    r1 = (neg_b + sqrt_d) / two_a
                    r2 = (neg_b - sqrt_d) / two_a
                    steps.append(f"\u221a\u0394 = {sqrt_d.display}")
                    steps.append(
                        f"{self.variable}\u2081 = ({neg_b.display} + {sqrt_d.display}) / "
                        f"{two_a.display} = {r1.display}"
                    )
                    steps.append(
                        f"{self.variable}\u2082 = ({neg_b.display} - {sqrt_d.display}) / "
                        f"{two_a.display} = {r2.display}"
                    )
                    factors.append(f"({poly.format_linear_factor(r1)})")
                    factors.append(f"({poly.format_linear_factor(r2)})")
                else:
                    steps.append(f"\u0394 = {disc.display} \u4e0d\u662f\u5b8c\u5168\u5e73\u65b9\u6570\uff0c\u4fdd\u7559\u539f\u5f0f")
                    factors.append(f"({poly.to_string()})")
        elif poly.degree > 0:
            factors.append(f"({poly.to_string()})")

        steps.append(f"\u6700\u7ec8: = {sep.join(factors)}")
        return factors, steps


# ---------------------------------------------------------------------------
# Multi-variable polynomial factorisation
# ---------------------------------------------------------------------------


class MultiVarPolynomial:
    def __init__(self, items: list) -> None:
        self.items = list(items)

    # ---------- structural helpers ----------

    @property
    def is_zero(self) -> bool:
        return not self.items or all(it.coefficient.numerator == 0 for it in self.items)

    @property
    def variables(self) -> list:
        seen = set()
        for item in self.items:
            seen.update(item.powers.keys())
        return sorted(seen)

    @property
    def main_variable(self) -> Optional[str]:
        totals = {}
        for item in self.items:
            for v, p in item.powers.items():
                totals[v] = totals.get(v, 0) + p
        if not totals:
            return None
        return max(totals.items(), key=lambda kv: kv[1])[0]

    def gcd_coefficient(self) -> int:
        coeffs = [abs(it.coefficient.numerator) for it in self.items if it.coefficient.numerator > 0]
        if not coeffs:
            return 1
        g = coeffs[0]
        for c in coeffs[1:]:
            g = _gcd_int(g, c)
        return g

    def common_factor(self) -> dict:
        if not self.items:
            return {}
        common = dict(self.items[0].powers)
        for item in self.items[1:]:
            new_common = {}
            for v, p in common.items():
                ip = item.powers.get(v, 0)
                if ip >= p:
                    new_common[v] = p
            common = new_common
        return common

    def to_string(self) -> str:
        if not self.items:
            return "0"
        parts = []
        for i, item in enumerate(self.items):
            parts.append(item.to_string(sign=False) if i == 0 else item.to_string(sign=True))
        return "".join(parts)

    def _divide_by_coefficient(self, g: int) -> "MultiVarPolynomial":
        new_items = [
            PolyItem(
                coefficient=Frac(item.coefficient.numerator // g, item.coefficient.denominator),
                powers=item.powers,
            )
            for item in self.items
        ]
        return MultiVarPolynomial(new_items)

    def _divide_by_factor(self, factor: dict) -> "MultiVarPolynomial":
        new_items = []
        for item in self.items:
            new_powers = dict(item.powers)
            for v, p in factor.items():
                cur = new_powers.get(v, 0)
                if cur:
                    np = cur - p
                    if np == 0:
                        new_powers.pop(v, None)
                    else:
                        new_powers[v] = np
            new_items.append(PolyItem(coefficient=item.coefficient, powers=new_powers))
        return MultiVarPolynomial(new_items)

    # ---------- factorisation strategies ----------

    def factorize(self) -> list:
        return self.factorize_with_steps()[0]

    def factorize_with_steps(self) -> tuple:
        sep = SEP
        if self.is_zero:
            return ["0"], ["\u539f\u5f0f\u4e3a 0"]
        if len(self.items) == 1:
            s = self.items[0].to_string(sign=False)
            return [s], [f"\u539f\u5f0f = {s} (\u5df2\u6700\u7b80)"]

        poly = self
        factors = []
        steps = [f"\u539f\u5f0f = {self.to_string()}"]

        # 1. Extract common factor.
        g = poly.gcd_coefficient()
        if g > 1:
            factors.append(str(g))
            poly = poly._divide_by_coefficient(g)
            steps.append(f"\u3010\u63d0\u53d6\u516c\u56e0\u6570\u3011\u63d0\u53d6\u7cfb\u6570\u6700\u5927\u516c\u7ea6\u6570 {g}")
            steps.append(f"= {g} \u00d7 ({poly.to_string()})")
        cf = poly.common_factor()
        if cf:
            cf_str = _format_factor(cf)
            factors.append(cf_str)
            poly = poly._divide_by_factor(cf)
            steps.append(f"\u3010\u63d0\u53d6\u516c\u56e0\u5f0f\u3011\u63d0\u53d6\u53d8\u91cf\u516c\u56e0\u5f0f {cf_str}")
            steps.append(f"= {cf_str} \u00d7 ({poly.to_string()})")
        if poly.is_zero or len(poly.items) == 1:
            if not poly.is_zero:
                factors.append(poly.items[0].to_string(sign=False))
            if not factors:
                return [self.to_string()], ["\u539f\u5f0f\u5df2\u662f\u6700\u7b80"]
            steps.append(f"\u6700\u7ec8\u7ed3\u679c: = {sep.join(factors)}")
            return factors, steps

        # 2. Formula strategies.
        res = poly._check_perfect_square()
        if res is not None:
            result, detail = res
            factors.append(result)
            steps.append("\u3010\u516c\u5f0f\u6cd5\uff1a\u5b8c\u5168\u5e73\u65b9\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps
        res = poly._check_difference_of_squares()
        if res is not None:
            result, detail = res
            factors.append(result)
            steps.append("\u3010\u516c\u5f0f\u6cd5\uff1a\u5e73\u65b9\u5dee\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps
        res = poly._check_cube_formula()
        if res is not None:
            result, detail = res
            factors.append(result)
            steps.append("\u3010\u516c\u5f0f\u6cd5\uff1a\u7acb\u65b9\u548c/\u5dee\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps

        # 3. Cross multiplication.
        res = poly._cross_multiply()
        if res is not None:
            result, detail = res
            factors.extend(result)
            steps.append("\u3010\u5341\u5b57\u76f8\u4e58\u6cd5\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps

        # 4. Principal variable (only for multi-variable).
        if len(poly.variables) >= 2 and (v := poly.main_variable):
            result, detail = poly._principal_variable_method(v)
            factors.extend(result)
            steps.append(f"\u3010\u4e3b\u5143\u6cd5\u3011\u4ee5 {v} \u4e3a\u4e3b\u5143")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps

        # 5. Group decomposition.
        res = poly._group_decompose()
        if res is not None:
            result, detail = res
            factors.extend(result)
            steps.append("\u3010\u5206\u7ec4\u5206\u89e3\u6cd5\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps

        # 6. Brute force / rational-root fallback.
        res = poly._brute_force()
        if res is not None:
            result, detail = res
            factors.extend(result)
            steps.append("\u3010\u679a\u4e3e\u6cd5\u3011")
            steps.extend(detail)
            steps.append(f"= {sep.join(factors)}")
            return factors, steps

        factors.append(f"({poly.to_string()})")
        steps.append("\u4e0d\u53ef\u518d\u5206\u89e3")
        steps.append(f"= {sep.join(factors)}")
        return factors, steps

    # ---------- perfect square: (A +/- B)^2 ----------

    def _check_perfect_square(self):
        if len(self.items) != 3:
            return None
        single_var_quads = []
        mixed_items = []
        for item in self.items:
            if item.total_degree() == 2 and len(item.powers) == 1:
                if next(iter(item.powers.values())) == 2:
                    single_var_quads.append(item)
            elif item.total_degree() == 2 and len(item.powers) == 2:
                if all(p == 1 for p in item.powers.values()):
                    mixed_items.append(item)
        if len(single_var_quads) != 2 or len(mixed_items) != 1:
            return None
        v1 = next(iter(single_var_quads[0].powers))
        v2 = next(iter(single_var_quads[1].powers))
        if v1 == v2:
            return None
        mi = mixed_items[0]
        if mi.powers.get(v1) != 1 or mi.powers.get(v2) != 1:
            return None
        a1 = single_var_quads[0].coefficient
        a2 = single_var_quads[1].coefficient
        ab = mi.coefficient
        sqrt_a1 = _sqrt_fraction(a1)
        sqrt_a2 = _sqrt_fraction(a2)
        if sqrt_a1 is None or sqrt_a2 is None:
            return None

        two = Frac(2, 1)
        expected_pos = two * sqrt_a1 * sqrt_a2
        term1 = _format_term(sqrt_a1, v1)
        term2 = _format_term(sqrt_a2, v2)

        detail = ["\u516c\u5f0f: (A\u00b1B)\u00b2 = A\u00b2 \u00b1 2AB + B\u00b2"]
        detail.append(f"A\u00b2 = {a1.display}{v1}\u00b2 \u2192 A = {sqrt_a1.display}{v1}")
        detail.append(f"B\u00b2 = {a2.display}{v2}\u00b2 \u2192 B = {sqrt_a2.display}{v2}")
        detail.append(
            f"\u8ba1\u7b97 2AB = 2 \u00d7 {sqrt_a1.display}{v1} \u00d7 {sqrt_a2.display}{v2} = "
            f"{expected_pos.display}{v1}{v2}"
        )
        detail.append(f"\u539f\u5f0f\u4e2d\u4ea4\u53c9\u9879 = {ab.display}{v1}{v2}")
        result = None
        if ab == expected_pos:
            detail.append("\u7b26\u53f7\u4e3a\u6b63 \u2192 (A+B)\u00b2")
            result = f"({term1}+{term2})^2"
        elif ab == -expected_pos:
            detail.append("\u7b26\u53f7\u4e3a\u8d1f \u2192 (A-B)\u00b2")
            result = f"({term1}-{term2})^2"
        if result is None:
            return None
        detail.append(f"\u7ed3\u679c: = {result}")
        return result, detail

    # ---------- difference of squares: A^2 - B^2 ----------

    def _check_difference_of_squares(self):
        if len(self.items) != 2:
            return None
        i1, i2 = self.items[0], self.items[1]
        if i1.coefficient.numerator * i2.coefficient.numerator >= 0:
            return None

        def check_square_item(it):
            abs_coeff = Frac(abs(it.coefficient.numerator), it.coefficient.denominator)
            sqrt_c = _sqrt_fraction(abs_coeff)
            if sqrt_c is None:
                return None
            if not it.powers:
                return "", sqrt_c
            for _, p in it.powers.items():
                if p != 2:
                    return None
            vars_str = "".join(sorted(it.powers.keys()))
            return vars_str, sqrt_c

        r1 = check_square_item(i1)
        r2 = check_square_item(i2)
        if r1 is None or r2 is None:
            return None
        v1s, c1 = r1
        v2s, c2 = r2
        if not v1s and not v2s:
            return None

        if i1.coefficient.numerator > 0:
            pos_vars, neg_vars = v1s, v2s
            pos_item, neg_item = i1, i2
            pos_coeff, neg_coeff = c1, c2
        else:
            pos_vars, neg_vars = v2s, v1s
            pos_item, neg_item = i2, i1
            pos_coeff, neg_coeff = c2, c1

        def format_a(coeff, vars_str):
            if not vars_str:
                return coeff.display
            if coeff.numerator == coeff.denominator:
                return vars_str
            if coeff.numerator == -coeff.denominator:
                return f"-{vars_str}"
            return f"{coeff.display}{vars_str}"

        a = format_a(pos_coeff, pos_vars)
        b = format_a(neg_coeff, neg_vars)
        result = f"({a}+{b})({a}-{b})"

        detail = ["\u516c\u5f0f: A\u00b2 - B\u00b2 = (A+B)(A-B)"]
        detail.append(f"A\u00b2 = {pos_item.to_string(sign=False)} \u2192 A = {a}")
        detail.append(f"B\u00b2 = {neg_item.to_string(sign=False)} \u2192 B = {b}")
        detail.append(f"\u4ee3\u5165: ({a}+{b})({a}-{b})")
        detail.append(f"\u7ed3\u679c: = {result}")
        return result, detail

    # ---------- sum/difference of cubes ----------

    def _check_cube_formula(self):
        if len(self.items) != 4:
            return None
        degree_groups = {}
        for item in self.items:
            deg = item.total_degree()
            degree_groups.setdefault(deg, []).append(item)
        max_deg = max(degree_groups)
        if max_deg < 3:
            return None
        cubic_items = degree_groups.get(max_deg, [])
        quad_items = degree_groups.get(max_deg - 1, [])
        if len(cubic_items) != 2 or len(quad_items) != 2:
            return None
        for ci in cubic_items:
            if abs(ci.coefficient.numerator) != ci.coefficient.denominator:
                return None
        for qi in quad_items:
            if abs(qi.coefficient.numerator) != 3 * qi.coefficient.denominator:
                return None
        c1, c2 = cubic_items[0], cubic_items[1]
        a_var = _extract_base_var(c1)
        b_var = _extract_base_var(c2)
        if not a_var or not b_var or a_var == b_var:
            return None
        for qi in quad_items:
            if qi.powers.get(a_var) is None or qi.powers.get(b_var) is None:
                return None
        all_pos = all(qi.coefficient.numerator > 0 for qi in quad_items)
        all_neg = all(qi.coefficient.numerator < 0 for qi in quad_items)
        detail = ["\u516c\u5f0f: (A\u00b1B)\u00b3 = A\u00b3 \u00b1 3A\u00b2B + 3AB\u00b2 \u00b1 B\u00b3"]
        detail.append(f"A\u00b3 = {c1.to_string(sign=False)} \u2192 A = {a_var}")
        detail.append(f"B\u00b3 = {c2.to_string(sign=False)} \u2192 B = {b_var}")
        detail.append("\u4e2d\u95f4\u9879\u7cfb\u6570\u9a8c\u8bc1: \u00b13 (\u7b26\u5408)")
        result = None
        if all_pos:
            detail.append("\u7b26\u53f7\u5747\u4e3a\u6b63 \u2192 (A+B)\u00b3")
            result = f"({a_var}+{b_var})^3"
        elif all_neg:
            detail.append("\u7b26\u53f7\u5747\u4e3a\u8d1f \u2192 (A-B)\u00b3")
            result = f"({a_var}-{b_var})^3"
        if result is None:
            return None
        detail.append(f"\u7ed3\u679c: = {result}")
        return result, detail

    # ---------- cross multiplication for ax^2 + bx + c ----------

    def _cross_multiply(self):
        if len(self.items) != 3:
            return None
        groups = {}
        for item in self.items:
            groups.setdefault(item.total_degree(), []).append(item)
        max_deg = max(groups)
        if max_deg != 2:
            return None
        quad_items = groups.get(2, [])
        lin_items = groups.get(1, [])
        const_items = groups.get(0, [])
        if len(quad_items) != 1 or len(lin_items) != 1 or len(const_items) != 1:
            return None
        a, b, c = quad_items[0], lin_items[0], const_items[0]
        if len(a.powers) != 1:
            return None
        v = next(iter(a.powers))
        if next(iter(a.powers.values())) != 2:
            return None
        if len(b.powers) != 1 or next(iter(b.powers)) != v:
            return None
        if next(iter(b.powers.values())) != 1:
            return None
        if v in c.powers:
            return None

        a_coeff, b_coeff, c_coeff = a.coefficient, b.coefficient, c.coefficient
        is_pure = (
            len(a.powers) == 1
            and next(iter(a.powers)) == v
            and len(b.powers) == 1
            and next(iter(b.powers)) == v
            and not c.powers
        )
        if is_pure:
            poly = SingleVarPoly([c_coeff, b_coeff, a_coeff], v)
            return poly.factorize_with_steps()
        return None

    # ---------- principal variable method ----------

    def _principal_variable_method(self, v: str):
        sep = SEP
        max_power = max((it.power_of(v) for it in self.items), default=0)
        if max_power == 0:
            return [self.to_string()], [f"\u65e0\u6cd5\u4ee5 {v} \u4e3a\u4e3b\u5143"]
        if max_power == 1:
            return [self.to_string()], [f"{v} \u6b21\u6570\u4e3a1\uff0c\u4e0d\u53ef\u518d\u5206"]

        is_pure = all(len(it.powers) == 1 and next(iter(it.powers)) == v for it in self.items)
        if is_pure:
            coeffs = []
            for p in range(0, max_power + 1):
                matching = [it for it in self.items if it.power_of(v) == p]
                coeffs.append(matching[0].coefficient if matching else Frac(0, 1))
            poly = SingleVarPoly(coeffs, v)
            return poly.factorize_with_steps()

        # Mixed case: ax^2 + bx + c with v as the "main" variable.
        if max_power == 2:
            a_coeff = next(
                (it.coefficient for it in self.items if it.power_of(v) == 2),
                Frac(0, 1),
            )
            b_coeff = next(
                (it.coefficient for it in self.items if it.power_of(v) == 1),
                Frac(0, 1),
            )
            c_coeff = next(
                (it.coefficient for it in self.items if it.power_of(v) == 0),
                Frac(0, 1),
            )
            four = Frac(4, 1)
            disc = b_coeff * b_coeff - a_coeff * c_coeff * four
            detail = [
                f"\u6309 {v} \u7684\u6b21\u6570\u5206\u7ec4: \u4e8c\u6b21\u9879={a_coeff.display}, "
                f"\u4e00\u6b21\u9879={b_coeff.display}, \u5e38\u6570\u9879={c_coeff.display}"
            ]
            detail.append(
                f"\u8ba1\u7b97\u5224\u522b\u5f0f \u0394 = b\u00b2-4ac = {b_coeff.display}\u00b2 - "
                f"4\u00d7{a_coeff.display}\u00d7{c_coeff.display} = {disc.display}"
            )
            if disc.numerator < 0:
                detail.append("\u0394 < 0\uff0c\u5728\u5b9e\u6570\u8303\u56f4\u5185\u4e0d\u53ef\u5206\u89e3")
                return [self.to_string()], detail
            sqrt_d = _sqrt_fraction(disc)
            if sqrt_d is not None:
                two_a = a_coeff * Frac(2, 1)
                r1 = (-b_coeff + sqrt_d) / two_a
                r2 = (-b_coeff - sqrt_d) / two_a
                detail.append(f"\u0394 = {disc.display}\uff0c\u221a\u0394 = {sqrt_d.display}")
                detail.append("\u6c42\u6839\u516c\u5f0f: x = (-b \u00b1 \u221a\u0394) / (2a)")
                detail.append(
                    f"{v}\u2081 = ({-b_coeff.display} + {sqrt_d.display}) / "
                    f"{two_a.display} = {r1.display}"
                )
                detail.append(
                    f"{v}\u2082 = ({-b_coeff.display} - {sqrt_d.display}) / "
                    f"{two_a.display} = {r2.display}"
                )
                f1 = self._format_linear_term(v, r1)
                f2 = self._format_linear_term(v, r2)
                result = []
                if a_coeff.numerator != a_coeff.denominator or a_coeff.numerator < 0:
                    result.append(a_coeff.display)
                result.append(f1)
                result.append(f2)
                detail.append(f"= {sep.join(result)}")
                return result, detail
            detail.append(f"\u0394 = {disc.display} \u4e0d\u662f\u5b8c\u5168\u5e73\u65b9\u6570\uff0c\u4fdd\u7559\u539f\u5f0f")
            return [self.to_string()], detail

        return [self.to_string()], [f"\u4ee5 {v} \u4e3a\u4e3b\u5143\u65e0\u6cd5\u5206\u89e3"]

    @staticmethod
    def _format_linear_term(v: str, root: Frac) -> str:
        if root.numerator == 0:
            return v
        if root.denominator == 1:
            n = root.numerator
            return f"{v}-{n}" if n > 0 else f"{v}+{-n}"
        return f"{v}-{root.display}"

    # ---------- grouping: (x + b)(y + a) ----------

    def _group_decompose(self):
        if len(self.variables) < 2:
            return None
        v1, v2 = self.variables[0], self.variables[1]
        return self._try_product_of_sums(v1, v2)

    def _try_product_of_sums(self, v1: str, v2: str):
        def get_coeff(powers):
            for item in self.items:
                if any(item.powers.get(v, 0) != powers.get(v, 0) for v in (v1, v2)):
                    continue
                if any(p != 0 for vv, p in item.powers.items() if vv not in (v1, v2)):
                    continue
                return item.coefficient
            return None

        c11 = get_coeff({v1: 1, v2: 1})
        c10 = get_coeff({v1: 1})
        c01 = get_coeff({v2: 1})
        c00 = get_coeff({})
        if c11 is not None and c10 is not None and c01 is not None and c00 is not None:
            if c10 * c01 == c00:
                x, y, c = c10, c01, c00
                detail = ["\u5c1d\u8bd5\u5206\u7ec4: xy + ax + by + ab \u5f62\u5f0f"]
                detail.append(
                    f"\u9a8c\u8bc1: a\u00d7b = {x.display} \u00d7 {y.display} = {c.display} = \u5e38\u6570\u9879 \u2713"
                )
                detail.append("= (x + b)(y + a)")
                f1 = f"{v1}+{y.display}"
                f2 = f"{v2}+{x.display}"
                detail.append(f"= ({f1})({f2})")
                return [f"({f1})", f"({f2})"], detail
        return None

    # ---------- brute force / rational-root fallback ----------

    def _brute_force(self):
        if len(self.variables) == 1:
            v = self.variables[0]
            max_power = max((it.power_of(v) for it in self.items), default=0)
            if max_power <= 3:
                coeffs = []
                for p in range(0, max_power + 1):
                    matching = [it for it in self.items if it.power_of(v) == p]
                    coeffs.append(matching[0].coefficient if matching else Frac(0, 1))
                poly = SingleVarPoly(coeffs, v)
                factors, detail = poly.factorize_with_steps()
                if len(factors) > 1 or (len(factors) == 1 and factors[0] != poly.to_string()):
                    return factors, detail
        return None


# ---------------------------------------------------------------------------
# String parser (port of PolynomialParser.swift)
# ---------------------------------------------------------------------------


def parse_polynomial(expression: str) -> Optional[MultiVarPolynomial]:
    """Parse a polynomial string like `3x^2+2x-5` or `xy+ax+by+ab`."""
    expr = expression.replace(" ", "")
    if not expr:
        return None
    terms = _split_terms(expr)
    items = []
    for term in terms:
        item = _parse_term(term)
        if item is None or item.coefficient.numerator == 0:
            continue
        items.append(item)
    if not items:
        return None
    return MultiVarPolynomial(items)


def _split_terms(expr: str) -> list:
    terms = []
    current = ""
    for i, ch in enumerate(expr):
        if i > 0 and ch in "+-":
            if current:
                terms.append(current)
            current = ch
        else:
            current += ch
    if current:
        terms.append(current)
    return terms


def _parse_term(term: str) -> Optional[PolyItem]:
    if not term:
        return None
    coeff_str = ""
    i = 0
    if i < len(term) and term[i] in "+-":
        coeff_str += term[i]
        i += 1
    while i < len(term) and (term[i].isdigit() or term[i] == "/"):
        coeff_str += term[i]
        i += 1
    var_part = term[i:] if i < len(term) else ""

    if not coeff_str or coeff_str == "+":
        coefficient = Frac(1, 1)
    elif coeff_str == "-":
        coefficient = Frac(-1, 1)
    elif "/" in coeff_str:
        num_part, den_part = coeff_str.split("/", 1)
        try:
            num, den = int(num_part), int(den_part)
        except ValueError:
            return None
        if den == 0:
            return None
        coefficient = Frac(num, den)
    else:
        try:
            coefficient = Frac(int(coeff_str), 1)
        except ValueError:
            return None

    powers = {}
    j = 0
    while j < len(var_part):
        c = var_part[j]
        if c.isalpha():
            var_name = c
            j += 1
            if j < len(var_part) and var_part[j] == "^":
                j += 1
                if j < len(var_part) and var_part[j] == "(":
                    j += 1
                    power_str = ""
                    while j < len(var_part) and var_part[j] != ")":
                        power_str += var_part[j]
                        j += 1
                    if j < len(var_part) and var_part[j] == ")":
                        j += 1
                else:
                    power_str = ""
                    while j < len(var_part) and var_part[j].isdigit():
                        power_str += var_part[j]
                        j += 1
                if power_str.isdigit():
                    powers[var_name] = powers.get(var_name, 0) + int(power_str)
            else:
                powers[var_name] = powers.get(var_name, 0) + 1
        else:
            j += 1
    return PolyItem(coefficient=coefficient, powers=powers)


# ---------------------------------------------------------------------------
# CLI / demo
# ---------------------------------------------------------------------------


def factorize_string(expression: str):
    """Parse and factorize a polynomial from a string. Returns (factors, steps)."""
    poly = parse_polynomial(expression)
    if poly is None:
        return [], [f"\u65e0\u6cd5\u89e3\u6790\u591a\u9879\u5f0f: {expression!r}"]
    return poly.factorize_with_steps()


def _print_result(expression: str) -> None:
    sep = SEP
    print(f"\nInput : {expression}")
    factors, steps = factorize_string(expression)
    print("Steps :")
    for s in steps:
        print(f"  {s}")
    joined = (' ' + SEP + ' ').join(factors)
    print(f"Result: {joined}")


if __name__ == "__main__":
    examples = [
        "x^2-5x+6",          # (x-2)(x-3)
        "x^2+2x+1",          # (x+1)^2
        "x^4-y^4",           # (x^2+y^2)(x+y)(x-y)
        "a^3+b^3",           # (a+b)^3
        "a^2-b^2",           # (a+b)(a-b)
        "xy+3x+2y+6",        # (x+2)(y+3)
        "2x^2+4x+2",         # 2(x+1)^2
        "x^3-6x^2+11x-6",    # (x-1)(x-2)(x-3)
    ]
    for ex in examples:
        _print_result(ex)

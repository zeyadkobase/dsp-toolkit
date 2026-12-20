"""Module 2 - Z-Transform Explorer.

X(z) = z^shift * B(z^-1) / A(z^-1) is expanded as

    X(z) = z^shift * ( sum_k c_k z^-k  +  sum_i sum_m  R_im / (1 - p_i z^-1)^m )

The ROC is a ring that contains no pole, so r distinct non-zero pole radii give
r + 1 possible ROCs, and each ROC gives a different x[n]:
    pole inside the ring   ->  right-sided   C(n+m-1, m-1) p^n u[n]
    pole outside the ring  ->  left-sided   -C(n+m-1, m-1) p^n u[-n-1]
"""
from dataclasses import dataclass
from math import factorial
import numpy as np
from .common import trim, poly_eval, poly_str, fmt


@dataclass
class Term:
    residue: complex
    pole: complex
    order: int


@dataclass
class ROC:
    inner: float            # 0 means the ROC reaches the origin
    outer: float            # inf means it reaches infinity
    text: str
    causal: bool
    stable: bool
    sidedness: str


def _binom(n, m):
    """C(n+m-1, m-1) written as a polynomial in n, valid for negative n too."""
    out = np.ones(np.shape(n))
    for i in range(1, m):
        out = out * (n + i)
    return out / factorial(m - 1)


class ZTransform:
    def __init__(self, b, a, shift=0, tol=1e-4):
        a, b = trim(np.asarray(a, float)), trim(np.asarray(b, float))
        if a[0] == 0:
            raise ValueError("a0 must be non-zero; use from_z_powers for general input")
        self.b, self.a, self.shift = b / a[0], a / a[0], int(shift)
        self._expand(tol)

    @classmethod
    def from_z_powers(cls, num, den):
        """num, den in DESCENDING powers of z, e.g. z/(z-0.5) -> [1, 0], [1, -0.5]."""
        num = np.trim_zeros(np.asarray(num, float), "f")
        den = np.trim_zeros(np.asarray(den, float), "f")
        return cls(num, den, shift=len(num) - len(den))

    # ---- partial fractions -------------------------------------------
    def _expand(self, tol):
        a, b = self.a, self.b
        groups = []                                   # distinct poles with multiplicity
        for p in np.roots(a):
            for g in groups:
                if abs(p - np.mean(g)) < tol * max(1, abs(p)):
                    g.append(p)
                    break
            else:
                groups.append([p])
        poles = []
        for g in groups:
            p = complex(np.mean(g))
            poles.append((complex(p.real, 0) if abs(p.imag) < 1e-6 * max(1, abs(p)) else p, len(g)))
        poles.sort(key=lambda q: (abs(q[0]), -q[0].imag))

        # long division in z^-1 until the remainder is proper
        direct, rem = np.zeros(0), b.copy()
        if len(b) >= len(a):
            q, r = np.polydiv(b[::-1], a[::-1])
            direct = q[::-1]
            rem = r[::-1]
        n = len(a) - 1
        rem = np.pad(rem, (0, max(0, n - len(rem))))[:n] if n else np.zeros(0)

        self.terms = []
        if n:
            # cover-up rule generalised to repeated poles: match the numerators
            #   rem = sum R_im * A(z^-1) / (1 - p_i z^-1)^m
            cols, keys = [], []
            for i, (p, mult) in enumerate(poles):
                for m in range(1, mult + 1):
                    c = np.array([1.0 + 0j])
                    for j, (q, mq) in enumerate(poles):
                        for _ in range(mq - m if j == i else mq):
                            c = np.convolve(c, [1, -q])
                    cols.append(np.pad(c, (0, n - len(c))))
                    keys.append((p, m))
            R = np.linalg.solve(np.array(cols).T, rem.astype(complex))
            for (p, m), r in zip(keys, R):
                self.terms.append(Term(complex(r), p, m))
        self.direct = direct
        self.poles = poles

    def __call__(self, z):
        z = np.asarray(z, complex)
        return z ** self.shift * poly_eval(self.b, 1 / z) / poly_eval(self.a, 1 / z)

    def expansion_error(self):
        """Largest relative difference between X(z) and its expansion."""
        r = max([abs(p) for p, _ in self.poles], default=1) * 1.37 + 0.5
        z = r * np.exp(1j * np.linspace(0.1, 3.0, 16))
        s = poly_eval(self.direct, 1 / z) if len(self.direct) else 0
        for t in self.terms:
            s = s + t.residue / (1 - t.pole / z) ** t.order
        ref = self(z)
        return float(np.max(np.abs(s * z ** self.shift - ref)) / np.max(np.abs(ref)))

    # ---- regions of convergence --------------------------------------
    def rocs(self):
        """All possible ROCs, from the outermost (right-sided) inwards."""
        radii = []
        for p, _ in self.poles:
            if not radii or abs(p) - radii[-1] > 1e-6:
                radii.append(abs(p))
        edges = [0.0] + radii + [np.inf]
        # direct terms (and the shift) can add poles at z = 0 or z = infinity
        nz = np.nonzero(np.abs(self.direct) > 1e-12)[0]
        last = (nz[-1] if len(nz) else 0) - self.shift
        out = []
        for lo, hi in reversed(list(zip(edges[:-1], edges[1:]))):
            outermost, innermost = np.isinf(hi), lo == 0
            causal = bool(outermost and self._first_index() >= 0)
            hole0 = innermost and len(nz) > 0 and last > 0
            if innermost and outermost:
                text = "all z" + (" except z = 0" if hole0 else "")
            elif outermost:
                text = f"|z| > {lo:.4g}"
            elif innermost:
                text = ("0 < " if hole0 else "") + f"|z| < {hi:.4g}"
            else:
                text = f"{lo:.4g} < |z| < {hi:.4g}"
            if outermost and not causal:
                text += " (except infinity)"
            side = ("finite" if innermost and outermost else "right-sided" if outermost
                    else "left-sided" if innermost else "two-sided")
            out.append(ROC(lo, hi, text, causal, bool(lo < 1 - 1e-9 and hi > 1 + 1e-9), side))
        return out

    def _first_index(self):
        nz = np.nonzero(np.abs(self.b) > 1e-12)[0]
        return (nz[0] if len(nz) else 0) - self.shift

    # ---- inverse transform -------------------------------------------
    def inverse(self, roc, n):
        """Samples of the x[n] that belongs to this ROC."""
        n = np.asarray(n, int)
        m = n + self.shift
        x = np.zeros(len(n), complex)
        for k, c in enumerate(self.direct):
            x[m == k] += c
        for t in self.terms:
            inside = abs(t.pole) <= roc.inner + 1e-9
            mask = m >= 0 if inside else m <= -1
            mm = m[mask].astype(float)
            x[mask] += (1 if inside else -1) * t.residue * _binom(mm, t.order) * t.pole ** mm
        return x.real if np.allclose(x.imag, 0, atol=1e-8 * max(1, np.abs(x).max(initial=0))) else x

    def formula(self, roc):
        """x[n] as text. Conjugate pole pairs are merged into a cosine."""
        s = f"{self.shift:+d}" if self.shift else ""
        nv = f"n{s}"
        expo = f"({nv})" if self.shift else "n"
        parts = []
        for k, c in enumerate(self.direct):
            if abs(c) > 1e-12:
                d = k - self.shift
                parts.append(f"{fmt(c)} δ[n{-d:+d}]" if d else f"{fmt(c)} δ[n]")
        for t in self.terms:
            if abs(t.residue) < 1e-10 or t.pole.imag < 0:
                continue
            inside = abs(t.pole) <= roc.inner + 1e-9
            c = t.residue if inside else -t.residue
            if inside:
                step = f"u[{nv}]"
            else:
                step = f"u[-n{-1 - self.shift:+d}]" if self.shift != -1 else "u[-n]"
            poly = "".join(f"({nv}+{i})" for i in range(1, t.order))
            if t.order > 2:
                poly += f"/{factorial(t.order - 1)}"
            poly += " " if poly else ""
            if t.pole.imag > 0:
                r, w = abs(t.pole), np.angle(t.pole)
                parts.append(f"{2 * abs(c):.5g} {poly}({r:.5g})^{expo} "
                             f"cos({w:.5g}{expo if self.shift else ' n'} {np.angle(c):+.5g}) {step}")
            else:
                parts.append(f"{fmt(c)} {poly}({fmt(t.pole)})^{expo} {step}")
        return " + ".join(parts).replace("+ -", "- ") or "0"

    def describe(self):
        pre = f"z^{self.shift} * " if self.shift else ""
        out = [f"X(z) = {pre}[{poly_str(self.b)}] / [{poly_str(self.a)}]", "Partial fractions:"]
        if np.any(np.abs(self.direct) > 1e-12):
            out.append(f"  direct part: {poly_str(self.direct)}")
        for t in self.terms:
            pw = f"^{t.order}" if t.order > 1 else ""
            out.append(f"  {fmt(t.residue)} / (1 - {fmt(t.pole)} z^-1){pw}")
        out.append("Possible signals:")
        for r in self.rocs():
            out.append(f"  ROC {r.text}: {r.sidedness}, "
                       f"{'causal' if r.causal else 'not causal'}, "
                       f"{'stable' if r.stable else 'not stable'}")
            out.append(f"      x[n] = {self.formula(r)}")
        return "\n".join(out)

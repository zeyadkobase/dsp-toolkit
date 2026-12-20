"""Module 1 - System Engine.

A system is stored as   a0 y[n] + a1 y[n-1] + ... = b0 x[n] + b1 x[n-1] + ...
so that                 H(z) = (b0 + b1 z^-1 + ...) / (a0 + a1 z^-1 + ...).
It can be created from coefficients, from a typed difference equation, or from
a block diagram made of gains, delays and adders.
"""
import re
import numpy as np
from .common import trim, poly_str, freq_response, fmt
from .z_explorer import ZTransform


class LTISystem:
    def __init__(self, b, a=(1.0,)):
        b, a = trim(np.asarray(b, float)), trim(np.asarray(a, float))
        if a[0] == 0:
            raise ValueError("a0 must be non-zero (y[n] has to appear in the equation)")
        self.b, self.a = b / a[0], a / a[0]

    # ---- ways to create a system -------------------------------------
    @classmethod
    def from_equation(cls, text):
        """Parse e.g. 'y[n] = 0.5 y[n-1] + x[n] - 2x[n-1]'."""
        s = text.replace(" ", "").replace("*", "").replace("−", "-")
        if s.count("=") != 1:
            raise ValueError("the equation needs exactly one '='")
        term = re.compile(r"([+-]?)(\d+(?:\.\d*)?(?:/\d+(?:\.\d*)?)?|\.\d+)?([xy])\[n(?:-(\d+))?\]")
        coef = {"x": {}, "y": {}}
        for side, part in zip((1, -1), s.split("=")):
            pos = 0
            while pos < len(part):
                m = term.match(part, pos)
                if not m or (pos > 0 and not m.group(1)):
                    raise ValueError(f"cannot read '{part[pos:]}' in '{text}'")
                num = m.group(2) or "1"
                val = (float(num.split("/")[0]) / float(num.split("/")[1])
                       if "/" in num else float(num))
                val *= -1 if m.group(1) == "-" else 1
                k = int(m.group(4) or 0)
                d = coef[m.group(3)]
                # y terms are collected on the left, x terms on the right
                d[k] = d.get(k, 0.0) + (side if m.group(3) == "y" else -side) * val
                pos = m.end()
        if not coef["y"]:
            raise ValueError("no y[n] term found")

        def dense(d):
            return [d.get(k, 0.0) for k in range(max(d, default=0) + 1)]
        return cls(dense(coef["x"]), dense(coef["y"]))

    @classmethod
    def from_block_diagram(cls, blocks, output, input_name="x"):
        """Build H(z) from a block diagram.

        blocks maps the name of each block's output signal to one of
            ("gain",  source, value)
            ("delay", source)  or  ("delay", source, k)
            ("add",   [source, "-source", ...])     a '-' subtracts the source
        The input signal is called 'x'.

        Each block gives one linear equation in the signal names, so the whole
        diagram is M(z^-1) v = r X(z) and Cramer's rule gives
            H(z) = det(M with the output column replaced by r) / det(M).
        Both determinants are polynomials in z^-1. Their coefficients are found
        by evaluating them on the unit circle and taking an inverse DFT.
        """
        names = list(blocks)
        if input_name in names:
            raise ValueError(f"'{input_name}' is the input and cannot be a block")
        if output not in names:
            raise ValueError(f"output '{output}' is not a block")
        idx = {s: i for i, s in enumerate(names)}
        edges, total_delay = [], 0          # (target, source, gain, delay)
        for name, blk in blocks.items():
            kind = blk[0]
            if kind == "gain":
                edges.append((name, blk[1], float(blk[2]), 0))
            elif kind == "delay":
                k = int(blk[2]) if len(blk) > 2 else 1
                if k < 1:
                    raise ValueError("a delay must be at least 1 sample")
                edges.append((name, blk[1], 1.0, k))
                total_delay += k
            elif kind == "add":
                for s in blk[1]:
                    edges.append((name, s.lstrip("+-"), -1.0 if s.startswith("-") else 1.0, 0))
            else:
                raise ValueError(f"unknown block type '{kind}'")
        for _, s, _, _ in edges:
            if s not in idx and s != input_name:
                raise ValueError(f"signal '{s}' is used but never defined")
        cls._check_delay_free_loop(names, edges)

        n, size = len(names), total_delay + 1
        num, den = np.empty(size, complex), np.empty(size, complex)
        for i, zinv in enumerate(np.exp(-2j * np.pi * np.arange(size) / size)):
            M, r = np.eye(n, dtype=complex), np.zeros(n, complex)
            for tgt, src, g, d in edges:
                if src == input_name:
                    r[idx[tgt]] += g * zinv ** d
                else:
                    M[idx[tgt], idx[src]] -= g * zinv ** d
            den[i] = np.linalg.det(M)
            M[:, idx[output]] = r
            num[i] = np.linalg.det(M)
        k = np.arange(size)
        inv_dft = np.exp(2j * np.pi * np.outer(k, k) / size) / size
        b, a = (inv_dft @ num).real, (inv_dft @ den).real
        b[np.abs(b) < 1e-12], a[np.abs(a) < 1e-12] = 0, 0
        return cls(b, a)

    @staticmethod
    def _check_delay_free_loop(names, edges):
        nxt = {s: [t for t, src, _, d in edges if src == s and d == 0] for s in names}
        state = {}

        def visit(s):
            state[s] = 1
            for t in nxt[s]:
                if state.get(t) == 1 or (t not in state and visit(t)):
                    return True
            state[s] = 2
            return False
        if any(s not in state and visit(s) for s in names):
            raise ValueError("the diagram has a delay-free loop and cannot be computed")

    # ---- time domain -------------------------------------------------
    def respond(self, x, y_init=()):
        """Run the recursion. y_init = [y[-1], y[-2], ...] (default: at rest)."""
        x = np.asarray(x)
        order = len(self.a) - 1
        past = list(y_init) + [0.0] * (order - len(y_init))
        y = np.zeros(len(x), dtype=np.result_type(x, float))
        for n in range(len(x)):
            acc = sum(bk * x[n - k] for k, bk in enumerate(self.b) if n >= k)
            for k in range(1, order + 1):
                acc -= self.a[k] * (y[n - k] if n >= k else past[k - n - 1])
            y[n] = acc
        return y

    def impulse_response(self, n=30):
        d = np.zeros(n)
        d[0] = 1
        return self.respond(d)

    # ---- z domain ----------------------------------------------------
    def exponential_response(self, alpha, y_init=(), gain=1.0):
        """Y(z) for x[n] = gain * alpha^n u[n], as a ZTransform object.

        With initial conditions the one-sided transform adds
            - sum_k a_k sum_{m=1..k} y[-m] z^-(k-m)
        to the numerator.
        """
        den = np.convolve(self.a, [1.0, -alpha])
        order = len(self.a) - 1
        past = list(y_init) + [0.0] * (order - len(y_init))
        ic = np.zeros(max(order, 1))
        for k in range(1, order + 1):
            for m in range(1, k + 1):
                ic[k - m] -= self.a[k] * past[m - 1]
        ic = np.convolve(ic, [1.0, -alpha])
        num = np.zeros(max(len(self.b), len(ic)))
        num[:len(self.b)] += gain * self.b
        num[:len(ic)] += ic
        return ZTransform(num, den)

    def poles(self):
        n = max(len(self.a), len(self.b))
        return np.roots(np.pad(self.a, (0, n - len(self.a))))

    def zeros(self):
        n = max(len(self.a), len(self.b))
        return np.roots(np.pad(self.b, (0, n - len(self.b))))

    def is_stable(self):
        return bool(np.all(np.abs(self.poles()) < 1 - 1e-9))

    def frequency_response(self, n=1024):
        return freq_response(self.b, self.a, n)

    def describe(self):
        return "\n".join([
            f"H(z) = [{poly_str(self.b)}] / [{poly_str(self.a)}]",
            "poles : " + (", ".join(fmt(p) for p in self.poles()) or "none"),
            "zeros : " + (", ".join(fmt(p) for p in self.zeros()) or "none"),
            "causal system is " + ("STABLE" if self.is_stable() else "NOT STABLE"),
        ])

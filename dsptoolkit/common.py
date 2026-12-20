"""Small helpers shared by all modules.

Convention used everywhere: a polynomial is a list of coefficients in
ascending powers of z^-1, so [1, -0.5] means 1 - 0.5 z^-1.
"""
import numpy as np


def poly_eval(c, zinv):
    """Evaluate c[0] + c[1] z^-1 + c[2] z^-2 + ... (Horner's rule)."""
    zinv = np.asarray(zinv, dtype=complex)
    out = np.zeros_like(zinv)
    for ck in reversed(np.atleast_1d(c)):
        out = out * zinv + ck
    return out


def trim(c, tol=1e-12):
    """Drop trailing (highest-delay) coefficients that are zero."""
    c = np.atleast_1d(np.asarray(c))
    scale = max(np.max(np.abs(c)), 1e-300)
    n = len(c)
    while n > 1 and abs(c[n - 1]) < tol * scale:
        n -= 1
    return c[:n]


def freq_response(b, a=(1.0,), n=1024, w=None):
    """H(e^jw) on 0..pi (n points), or at the frequencies w."""
    if w is None:
        w = np.linspace(0, np.pi, n)
    w = np.asarray(w, dtype=float)
    zinv = np.exp(-1j * w)
    return w, poly_eval(b, zinv) / poly_eval(a, zinv)


def db(x, floor=1e-12):
    return 20 * np.log10(np.maximum(np.abs(x), floor))


def fmt(x, digits=5):
    """Short text for a real or complex number."""
    x = complex(x)
    if abs(x.imag) < 1e-9 * max(1.0, abs(x)):
        return f"{x.real + 0.0:.{digits}g}"
    sign = "+" if x.imag >= 0 else "-"
    return f"({x.real:.{digits}g} {sign} j{abs(x.imag):.{digits}g})"


def poly_str(c, var="z"):
    """Readable text for a polynomial in z^-1."""
    parts = []
    for k, ck in enumerate(np.atleast_1d(c)):
        if abs(ck) < 1e-12:
            continue
        neg = not np.iscomplexobj(ck) and ck < 0
        mag = -ck if neg else ck
        s = "" if (k and abs(mag - 1) < 1e-12) else fmt(mag)
        if k:
            s += (" " if s else "") + f"{var}^-{k}"
        parts.append((" - " if neg else " + ") + s)
    if not parts:
        return "0"
    out = "".join(parts)
    return ("-" + out[3:]) if out.startswith(" - ") else out[3:]

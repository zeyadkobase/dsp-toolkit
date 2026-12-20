"""Module 5 - IIR Designer: Butterworth and Chebyshev I, bilinear transformation.

All edges are digital frequencies in rad/sample. The steps are
    prewarp    Omega = (2/T) tan(w/2)
    order      from the attenuation needed at the stopband edge
    design     analog poles -> bilinear map z = (1 + sT/2) / (1 - sT/2)
T cancels out of the result; T = 1 is the default.
"""
from dataclasses import dataclass
from math import acosh, asinh, ceil, cosh, log10, pi, sinh, sqrt, tan
import numpy as np
from .common import freq_response, db


def prewarp(w, T=1.0):
    return 2 / T * tan(w / 2)


def hz(f, fs):
    """Hz -> rad/sample."""
    return 2 * pi * f / fs


@dataclass
class Spec:
    """Low-pass if wp < ws, high-pass if wp > ws."""
    wp: float           # passband edge, rad/sample
    ws: float           # stopband edge, rad/sample
    Ap: float           # largest passband loss, dB
    As: float           # smallest stopband attenuation, dB
    T: float = 1.0

    def __post_init__(self):
        if not (0 < self.wp < pi and 0 < self.ws < pi) or self.wp == self.ws:
            raise ValueError("edges must differ and lie between 0 and pi rad/sample")
        if not 0 < self.Ap < self.As:
            raise ValueError("need 0 < Ap < As in dB")

    @property
    def kind(self):
        return "low-pass" if self.wp < self.ws else "high-pass"

    @property
    def selectivity(self):
        """Prewarped stopband edge of the normalised low-pass prototype."""
        r = prewarp(self.ws, self.T) / prewarp(self.wp, self.T)
        return r if r > 1 else 1 / r

    @property
    def discrimination(self):
        """sqrt((10^(As/10) - 1) / (10^(Ap/10) - 1))"""
        return sqrt((10 ** (self.As / 10) - 1) / (10 ** (self.Ap / 10) - 1))


def butterworth_order(spec):
    """(N before rounding, N)."""
    n = log10(spec.discrimination) / log10(spec.selectivity)
    return n, max(1, ceil(n - 1e-9))


def chebyshev_order(spec):
    n = acosh(spec.discrimination) / acosh(spec.selectivity)
    return n, max(1, ceil(n - 1e-9))


@dataclass
class IIRFilter:
    family: str
    N: int
    z: np.ndarray
    p: np.ndarray
    k: float
    spec: Spec
    analog_cutoff: float     # 3 dB edge (Butterworth) or ripple edge (Chebyshev), rad/s

    @property
    def ba(self):
        return np.real(self.k * np.poly(self.z)), np.real(np.poly(self.p))

    @property
    def sos(self):
        """Second-order sections [b0 b1 b2 1 a1 a2], gain in the first one.

        All zeros are at the same point (z = -1 or z = +1), so pairing is easy.
        """
        z0 = float(np.real(self.z[0]))
        rows = []
        for p in sorted(self.p, key=abs):
            if p.imag > 1e-12:
                rows.append([1, -2 * z0, z0 * z0, 1, -2 * p.real, abs(p) ** 2])
            elif abs(p.imag) <= 1e-12:
                rows.append([1, -z0, 0, 1, -p.real, 0])
        s = np.array(rows, float)
        s[0, :3] *= self.k
        return s

    def response(self, w):
        H = np.ones(len(w), complex)
        for r in self.sos:
            H = H * freq_response(r[:3], r[3:], w=w)[1]
        return np.asarray(w), H

    def filter(self, x):
        """Run the sections one after the other (transposed direct form II)."""
        y = np.asarray(x, float)
        for b0, b1, b2, _, a1, a2 in self.sos:
            out, s1, s2 = np.empty(len(y)), 0.0, 0.0
            for n, v in enumerate(y.tolist()):
                o = b0 * v + s1
                s1 = b1 * v - a1 * o + s2
                s2 = b2 * v - a2 * o
                out[n] = o
            y = out
        return y

    def check(self, n=8192):
        """Worst passband loss and stopband attenuation against the mask."""
        s = self.spec
        lp = s.kind == "low-pass"
        wpb = np.linspace(0 if lp else s.wp, s.wp if lp else pi, n)
        wsb = np.linspace(s.ws if lp else 0, pi if lp else s.ws, n)
        loss = float(-db(self.response(wpb)[1]).min())
        att = float(-db(self.response(wsb)[1]).max())
        return {"passband_loss_db": loss, "stopband_att_db": att,
                "pass_ok": loss <= s.Ap + 1e-6, "stop_ok": att >= s.As - 1e-6,
                "stable": bool(np.all(np.abs(self.p) < 1))}


def design(spec, family="butter", N=None, match="passband"):
    """Design the filter. match='stopband' puts the spare margin of a
    Butterworth filter in the passband instead of the stopband."""
    if family not in ("butter", "cheby1"):
        raise ValueError("family must be 'butter' or 'cheby1'")
    if match not in ("passband", "stopband"):
        raise ValueError("match must be 'passband' or 'stopband'")
    N = N or (butterworth_order if family == "butter" else chebyshev_order)(spec)[1]
    k = np.arange(1, N + 1)
    th = pi * (2 * k - 1) / (2 * N)
    eps = sqrt(10 ** (spec.Ap / 10) - 1)
    if family == "butter":
        proto, dc = -np.sin(th) + 1j * np.cos(th), 1.0
        if match == "passband":
            wc = eps ** (-1 / N)
        else:
            wc = spec.selectivity / (10 ** (spec.As / 10) - 1) ** (1 / (2 * N))
        proto = proto * wc
    else:
        mu = asinh(1 / eps) / N
        proto = -sinh(mu) * np.sin(th) + 1j * cosh(mu) * np.cos(th)
        dc = 1.0 if N % 2 else 1 / sqrt(1 + eps ** 2)
        wc = 1.0
    proto = np.where(np.abs(proto.imag) < 1e-12, proto.real, proto)
    # prototype edge 1 rad/s -> the prewarped passband edge
    Op = prewarp(spec.wp, spec.T)
    lp = spec.kind == "low-pass"
    s_poles = proto * Op if lp else Op / proto
    cutoff = wc * Op if lp else Op / wc
    c = spec.T / 2
    p = (1 + c * s_poles) / (1 - c * s_poles)
    z = np.full(N, -1.0 if lp else 1.0)
    ref = 1.0 if lp else -1.0                 # unit prototype gain point
    gain = float(np.real(dc * np.prod(ref - p) / np.prod(ref - z)))
    return IIRFilter(family, N, z, p, gain, spec, cutoff)

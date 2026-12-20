"""Random comparisons with SciPy / NumPy. Each returns the largest difference."""
import numpy as np
from math import pi
from scipy import signal
from dsptoolkit.system_engine import LTISystem
from dsptoolkit.z_explorer import ZTransform
from dsptoolkit import spectral as sp, fir_designer as fir, iir_designer as iir
from dsptoolkit.common import freq_response

RUNS = 50


def _system(g):
    r, th = g.uniform(0.2, 0.9), g.uniform(0.3, 2.8)
    a = np.convolve([1, -2 * r * np.cos(th), r * r], [1, -g.uniform(-0.9, 0.9)])
    return g.normal(size=g.integers(1, 6)), a


def lfilter():
    g, e = np.random.default_rng(1), 0
    for _ in range(RUNS):
        b, a = _system(g)
        x = g.normal(size=80)
        e = max(e, np.abs(LTISystem(b, a).respond(x) - signal.lfilter(b, a, x)).max())
    return e


def residuez():
    """Compares sorted residues; b is kept shorter than a so there is no direct part."""
    g, e = np.random.default_rng(2), 0
    for _ in range(RUNS):
        b, a = _system(g)
        b = b[:3]
        r, p, _ = signal.residuez(b, a)
        for t in ZTransform(b, a).terms:
            i = np.argmin(np.abs(p - t.pole))
            e = max(e, abs(r[i] - t.residue), abs(p[i] - t.pole))
    return e


def freqz():
    g, e = np.random.default_rng(3), 0
    for _ in range(RUNS):
        b, a = _system(g)
        w, H = freq_response(b, a, 256)
        e = max(e, np.abs(H - signal.freqz(b, a, w)[1]).max())
    return e


def fft():
    g, e = np.random.default_rng(4), 0
    for N in range(1, 130):
        x = g.normal(size=N) + 1j * g.normal(size=N)
        e = max(e, np.abs(sp.dft(x) - np.fft.fft(x)).max(), np.abs(sp.idft(sp.dft(x)) - x).max())
    return e


def convolve():
    g, e = np.random.default_rng(5), 0
    for _ in range(RUNS):
        x, h = g.normal(size=g.integers(1, 30)), g.normal(size=g.integers(1, 30))
        L = len(x) + len(h) - 1
        e = max(e, np.abs(sp.linear_convolution(x, h) - np.convolve(x, h)).max(),
                np.abs(sp.circular_convolution(x, h, L) - np.convolve(x, h)).max())
    return e


def frequency_samples():
    """The designed response must pass through the requested samples."""
    g, e = np.random.default_rng(6), 0
    for M in range(3, 60):
        for alpha in (0, 0.5):
            w = fir.sample_frequencies(M, alpha)
            Hr = g.normal(size=len(w))
            if M % 2 == 0 and alpha == 0:
                Hr[-1] = 0
            h = fir.frequency_sampling(Hr, M, alpha)
            H = signal.freqz(h, 1, w)[1] * np.exp(1j * w * (M - 1) / 2)
            e = max(e, np.abs(H - Hr).max())
    return e


def random_specs(n=200, seed=7):
    g = np.random.default_rng(seed)
    while n:
        e = np.sort(g.uniform(0.05, 0.9, 2))
        if e[1] - e[0] < 0.05:
            continue
        if n % 2:
            e = e[::-1]
        yield iir.Spec(e[0] * pi, e[1] * pi, g.uniform(0.1, 3), g.uniform(20, 70))
        n -= 1


def orders():
    """Number of specs (out of 400 orders) where N differs from SciPy."""
    bad = 0
    for s in random_specs():
        args = (s.wp / pi, s.ws / pi, s.Ap, s.As)
        bad += iir.butterworth_order(s)[1] != signal.buttord(*args)[0]
        bad += iir.chebyshev_order(s)[1] != signal.cheb1ord(*args)[0]
    return bad


def responses():
    e, w = 0, np.linspace(0.001, pi - 0.001, 400)
    for s in random_specs():
        bt = "low" if s.kind == "low-pass" else "high"
        N, wn = signal.buttord(s.wp / pi, s.ws / pi, s.Ap, s.As)
        ref = signal.butter(N, wn, bt, output="sos")
        e = max(e, np.abs(iir.design(s).response(w)[1] - signal.sosfreqz(ref, w)[1]).max())
        N, wn = signal.cheb1ord(s.wp / pi, s.ws / pi, s.Ap, s.As)
        ref = signal.cheby1(N, s.Ap, wn, bt, output="sos")
        e = max(e, np.abs(iir.design(s, "cheby1").response(w)[1] - signal.sosfreqz(ref, w)[1]).max())
    return e


def sos_filtering():
    g, e = np.random.default_rng(8), 0
    for s in random_specs(20, 9):
        f, x = iir.design(s, "cheby1"), g.normal(size=300)
        e = max(e, np.abs(f.filter(x) - signal.sosfilt(f.sos, x)).max())
    return e


REFERENCES = [
    ("System Engine", "scipy.signal.lfilter", "50 random systems, 80 samples", lfilter, 1e-9),
    ("Z-Transform Explorer", "scipy.signal.residuez", "50 random third-order systems", residuez, 1e-7),
    ("System Engine", "scipy.signal.freqz", "50 random systems, 256 frequencies", freqz, 1e-9),
    ("Spectral Module", "numpy.fft.fft", "every N from 1 to 129", fft, 1e-9),
    ("Spectral Module", "numpy.convolve", "50 random pairs", convolve, 1e-9),
    ("FIR Designer", "scipy.signal.freqz", "M = 3 to 59, both sample grids", frequency_samples, 1e-9),
    ("IIR Designer", "buttord, cheb1ord", "400 orders: number that differ", orders, 0.5),
    ("IIR Designer", "butter, cheby1", "400 designs, complex response", responses, 1e-6),
    ("IIR Designer", "scipy.signal.sosfilt", "20 filters, 300 samples", sos_filtering, 1e-9),
]

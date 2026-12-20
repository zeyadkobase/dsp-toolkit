"""Hand-solved cases. The working for each one is in docs/hand_solutions.md.

Every case returns (toolkit result, hand result). test_hand_cases.py checks
them and make_validation_table.py writes them to results/validation_table.*
"""
import numpy as np
from math import pi, sqrt, log10
from dsptoolkit.system_engine import LTISystem
from dsptoolkit.z_explorer import ZTransform
from dsptoolkit import spectral as sp, fir_designer as fir, iir_designer as iir

n = np.arange(12)
m = np.arange(-6, 10)
u, v = (m >= 0) * 1.0, (m <= -1) * 1.0          # u[n] and u[-n-1]
mf = m.astype(float)
CASES = []


def case(cid, module, title, tol=1e-9):
    def deco(f):
        CASES.append(dict(id=cid, module=module, title=title, tol=tol, run=f))
        return f
    return deco


# ---- System Engine -------------------------------------------------------
@case("S1", "System Engine", "y[n] = 0.5y[n-1] + x[n], input (1/4)^n u[n]")
def _():
    s = LTISystem.from_equation("y[n] = 0.5 y[n-1] + x[n]")
    Y = s.exponential_response(0.25)
    return (np.r_[s.impulse_response(12), s.respond(0.25 ** n), Y.inverse(Y.rocs()[0], n)],
            np.r_[0.5 ** n, np.tile(2 * 0.5 ** n - 0.25 ** n, 2)])


@case("S2", "System Engine", "y[n] = 3/4 y[n-1] - 1/8 y[n-2] + x[n], impulse response")
def _():
    s = LTISystem.from_equation("y[n] = 3/4 y[n-1] - 1/8 y[n-2] + x[n]")
    return s.impulse_response(12), 2 * 0.5 ** n - 0.25 ** n


@case("S3", "System Engine", "Direct form II block diagram, H(z) and h[n]")
def _():
    s = LTISystem.from_block_diagram({
        "w": ("add", ["x", "fb"]), "d": ("delay", "w"),
        "fb": ("gain", "d", 0.5), "ff": ("gain", "d", 2), "y": ("add", ["w", "ff"])}, "y")
    return np.r_[s.b, s.a, s.impulse_response(12)], np.r_[1, 2, 1, -0.5, 5 * 0.5 ** n - 4 * (n == 0)]


@case("S4", "System Engine", "S1 with the initial condition y[-1] = 4")
def _():
    s = LTISystem([1], [1, -0.5])
    Y = s.exponential_response(0.25, [4])
    return np.r_[s.respond(0.25 ** n, [4]), Y.inverse(Y.rocs()[0], n)], np.tile(4 * 0.5 ** n - 0.25 ** n, 2)


@case("S5", "System Engine", "S1 driven at its own pole, input (1/2)^n u[n]")
def _():
    s = LTISystem([1], [1, -0.5])
    Y = s.exponential_response(0.5)
    return np.r_[s.respond(0.5 ** n), Y.inverse(Y.rocs()[0], n)], np.tile((n + 1) * 0.5 ** n, 2)


# ---- Z-Transform Explorer ------------------------------------------------
def every_signal(X):
    return np.concatenate([X.inverse(r, m) for r in X.rocs()])


@case("Z1", "Z-Transform Explorer", "1 / (1 - 1.5z^-1 + 0.5z^-2), all three ROCs")
def _():
    h = 0.5 ** mf
    return every_signal(ZTransform([1], [1, -1.5, 0.5])), np.r_[(2 - h) * u, -2 * v - h * u, (h - 2) * v]


@case("Z2", "Z-Transform Explorer", "Double pole at 1/2 and a pole at 2, all three ROCs")
def _():
    X = ZTransform([1], np.convolve([1, -1, 0.25], [1, -2]))
    d, g = (-4 / 9 - (mf + 1) / 3) * 0.5 ** mf, 16 / 9 * 2.0 ** mf
    return every_signal(X), np.r_[(d + g) * u, d * u - g * v, -(d + g) * v]


@case("Z3", "Z-Transform Explorer", "Complex poles 1/2 ± j/2, both ROCs")
def _():
    c = sqrt(2) * 2 ** (-mf / 2) * np.cos(pi * mf / 4 - pi / 4)
    return every_signal(ZTransform([1], [1, -1, 0.5])), np.r_[c * u, -c * v]


@case("Z4", "Z-Transform Explorer", "Improper fraction, long division first")
def _():
    X = ZTransform([1, 3, 11 / 6, 1 / 3], [1, 5 / 6, 1 / 6])
    return (X.inverse(X.rocs()[0], m),
            (m == 0) + 2.0 * (m == 1) + (-(-0.5) ** mf + (-1 / 3) ** mf) * u)


# ---- Spectral Module -----------------------------------------------------
@case("D1", "Spectral Module", "4-point DFT of {0, 1, 2, 3}")
def _():
    return sp.dft([0, 1, 2, 3]), np.array([6, -2 + 2j, -2, -2 - 2j])


@case("D2", "Spectral Module", "{2,1,2,1} circularly convolved with {1,2,3,4}")
def _():
    x, h = [2, 1, 2, 1], [1, 2, 3, 4]
    return np.r_[sp.circular_convolution(x, h), sp.circular_convolution_dft(x, h)], np.tile([14, 16, 14, 16], 2)


@case("D3", "Spectral Module", "{1,2,3,4} with {1,1,1}: linear, N = 4 and N = 6")
def _():
    x, h = [1, 2, 3, 4], [1, 1, 1]
    return (np.r_[sp.linear_convolution(x, h), sp.circular_convolution(x, h, 4), sp.circular_convolution(x, h, 6)],
            np.r_[[1, 3, 6, 9, 7, 4], [8, 7, 6, 9], [1, 3, 6, 9, 7, 4]])


@case("D4", "Spectral Module", "8-point DFT of cos(pi n / 2)")
def _():
    return sp.dft(np.cos(pi * np.arange(8) / 2)), np.array([0, 0, 4, 0, 0, 0, 4, 0.0])


# ---- FIR Designer --------------------------------------------------------
@case("F1", "FIR Designer", "Low-pass, M = 15, Hr = {1,1,1,1,0.4,0,0,0} (printed to 7 figures)", 1e-6)
def _():
    h = fir.frequency_sampling([1, 1, 1, 1, 0.4, 0, 0, 0], 15)
    return h[:8], np.array([-0.01412893, -0.001945309, 0.04000004, 0.01223454,
                            -0.09138802, -0.01808986, 0.3133176, 0.52])


@case("F2", "FIR Designer", "M = 3, Hr = {1, 0}: the 3-point moving average")
def _():
    return fir.frequency_sampling([1, 0], 3), np.ones(3) / 3


@case("F3", "FIR Designer", "M = 4, Hr = {1, 1/sqrt 2, 0}")
def _():
    return fir.frequency_sampling([1, 1 / sqrt(2), 0], 4), np.array([0, 0.5, 0.5, 0])


@case("F4", "FIR Designer", "Type and 3 dB edges of four short filters", 5e-4)
def _():
    want = [([.5, .5], "low-pass", "II", [0.5]),
            ([-.25, .5, -.25], "high-pass", "I", [np.arccos(1 - sqrt(2)) / pi]),
            ([.5, 0, -.5], "band-pass", "III", [0.25, 0.75]),
            ([.5, 0, .5], "band-stop", "I", [0.25, 0.75])]
    got, exp = [], []
    for h, kind, sym, edges in want:
        c = fir.classify(h)
        assert (c["type"], fir.linear_phase_type(h)) == (kind, sym)
        got += c["edges_pi"]
        exp += edges
    return np.array(got), np.array(exp)


# ---- IIR Designer --------------------------------------------------------
@case("I1", "IIR Designer", "wp = 0.2pi, ws = 0.3pi, 1 dB, 15 dB: both orders", 5e-4)
def _():
    s = iir.Spec(0.2 * pi, 0.3 * pi, 1, 15)
    (nb, Nb), (nc, Nc) = iir.butterworth_order(s), iir.chebyshev_order(s)
    return np.array([nb, Nb, nc, Nc]), np.array([5.3045, 6, 3.0141, 4])


HALF_POWER = 10 * log10(2)


@case("I2", "IIR Designer", "First-order Butterworth, 3 dB at pi/2")
def _():
    f = iir.design(iir.Spec(pi / 2, 0.8 * pi, HALF_POWER, 10))
    b, a = f.ba
    return np.r_[f.N, b, a], np.array([1, 0.5, 0.5, 1, 0])


@case("I3", "IIR Designer", "Second-order Butterworth, 3 dB at pi/2")
def _():
    f = iir.design(iir.Spec(pi / 2, 0.8 * pi, HALF_POWER, 15))
    b, a = f.ba
    g = 1 / (2 + sqrt(2))
    return np.r_[f.N, b, a], np.array([2, g, 2 * g, g, 1, 0, (2 - sqrt(2)) * g])


@case("I4", "IIR Designer", "High-pass version of I3")
def _():
    f = iir.design(iir.Spec(pi / 2, 0.2 * pi, HALF_POWER, 15))
    b, a = f.ba
    g = 1 / (2 + sqrt(2))
    return np.r_[f.N, b, a], np.array([2, g, -2 * g, g, 1, 0, (2 - sqrt(2)) * g])


def error(c):
    got, want = c["run"]()
    return float(np.max(np.abs(np.asarray(got) - np.asarray(want))))

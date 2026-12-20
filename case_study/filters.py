"""The ECG specification and the filters that meet it."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dsptoolkit import fir_designer as fir, iir_designer as iir      # noqa: E402

FS = 360.0
STOP_LOW, PASS_LOW, PASS_HIGH, STOP_HIGH = 0.30, 0.67, 40.0, 59.0     # Hz
RIPPLE, ATT_LOW, ATT_HIGH = 1.0, 20.0, 40.0                           # dB

HP = iir.Spec(iir.hz(PASS_LOW, FS), iir.hz(STOP_LOW, FS), RIPPLE / 2, ATT_LOW)
LP = iir.Spec(iir.hz(PASS_HIGH, FS), iir.hz(STOP_HIGH, FS), RIPPLE / 2, ATT_HIGH)
# each section may lose half of the 1 dB, because the losses of a cascade add


class Cascade:
    def __init__(self, family):
        self.hp, self.lp = iir.design(HP, family), iir.design(LP, family)
        self.order = self.hp.N + self.lp.N
        # b1, b2, a1, a2 per second-order section, b1, a1 per first-order
        # section, and one gain per filter
        self.multipliers = sum(4 * (f.N // 2) + 2 * (f.N % 2) + 1 for f in (self.hp, self.lp))

    def response(self, w):
        return self.hp.response(w)[1] * self.lp.response(w)[1]

    def __call__(self, x):
        return self.lp.filter(self.hp.filter(x))


class LinearPhase:
    """Frequency-sampling band-pass with one transition sample at the lower
    edge and two at the upper edge."""

    def __init__(self, M, low=0.9, high=(0.6, 0.11)):
        self.wk = fir.sample_frequencies(M)
        f = self.wk * FS / (2 * np.pi)
        self.Hr = ((f >= PASS_LOW - 1e-9) & (f <= PASS_HIGH + 0.5)).astype(float)
        i = np.nonzero(self.Hr)[0]
        self.Hr[i[0] - 1] = low
        self.Hr[i[-1] + 1:i[-1] + 1 + len(high)] = high
        self.h = fir.frequency_sampling(self.Hr, M)
        self.M, self.delay = M, (M - 1) // 2

    def response(self, w):
        return fir.freq_response(self.h, w=w)[1]

    def __call__(self, x):
        """Output has the same length as x; the first samples are the start-up."""
        return np.convolve(x, self.h)[:len(x)]


def check(response, n=4000):
    """Worst values against the specification."""
    g = lambda f1, f2: 20 * np.log10(np.abs(response(iir.hz(np.linspace(f1, f2, n), FS))) + 1e-15)
    pb = np.r_[g(PASS_LOW, 2), g(2, PASS_HIGH)]
    r = {"pass_dev": float(np.abs(pb).max()), "att_low": float(-g(0.0, STOP_LOW).max()),
         "att_high": float(-g(STOP_HIGH, FS / 2).max())}
    r["ok"] = r["pass_dev"] <= RIPPLE + 1e-6 and r["att_low"] >= ATT_LOW - 1e-6 and r["att_high"] >= ATT_HIGH - 1e-6
    return r


def shortest_fir(start=701, stop=1301):
    """Search odd lengths and the lower transition value. Takes a minute or two."""
    for M in range(start, stop, 2):
        for low in np.arange(0.0, 0.96, 0.05):
            if check(LinearPhase(M, low).response, 1500)["ok"]:
                return M, float(low)


if __name__ == "__main__":
    print("shortest length found:", shortest_fir())

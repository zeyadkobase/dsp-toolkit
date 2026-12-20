"""Case study C: cleaning a real ECG recording (MIT-BIH record 208).

    python case_study/run_case_study.py

writes the figures and case_study.json to results/.
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from filters import FS, Cascade, LinearPhase, check, HP, LP            # noqa: E402
from dsptoolkit import iir_designer as iir, spectral as sp             # noqa: E402
from dsptoolkit import plots                                           # noqa: E402
from dsptoolkit.plots import BLUE, ORANGE, AQUA, GREY, MASK            # noqa: E402

OUT = HERE.parent / "results"
OUT.mkdir(exist_ok=True)
NAMES = ("FIR", "Butterworth", "Chebyshev I")
COLORS = dict(zip(NAMES, (BLUE, ORANGE, AQUA)))


def load():
    adc = np.load(HERE / "ecg_record208.npz")["adc"].astype(float)
    return (adc - 1024) / 200                       # ADC counts -> mV


_W = {}


def spectrum(x, N=1800):
    """Power per DFT bin (mV^2), averaged over 5 s blocks with a Hann window,
    using the toolkit's own DFT matrix. Bin spacing 0.2 Hz."""
    if N not in _W:
        _W[N] = sp.dft_matrix(N)[:N // 2 + 1]
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)
    blocks = np.array([x[i:i + N] * win for i in range(0, len(x) - N + 1, N // 2)])
    X = blocks @ _W[N].T
    P = np.mean(np.abs(X) ** 2, axis=0) * 2 / (N * np.sum(win ** 2))
    P[[0, -1]] /= 2
    return np.arange(N // 2 + 1) * FS / N, P


def band(f, P, lo, hi):
    return float(P[(f >= lo - 1e-9) & (f <= hi + 1e-9)].sum())


def best_shift(y, ref, limit):
    """Delay (samples) that lines y up with ref best."""
    c = [np.dot(y[limit + d:len(y) - limit + d], ref[limit:len(ref) - limit]) for d in range(limit)]
    return int(np.argmax(c))


def snr(ref, y):
    return float(10 * np.log10(np.sum(ref ** 2) / np.sum((y - ref) ** 2)))


def main():
    x = load()
    fir = LinearPhase(1075)
    filt = {"FIR": fir, "Butterworth": Cascade("butter"), "Chebyshev I": Cascade("cheby1")}
    res = {"filters": {}, "real": {}, "snr": {}}

    # ---- the designs ---------------------------------------------------
    res["orders"] = {n: {"butter": iir.butterworth_order(s), "cheby1": iir.chebyshev_order(s)}
                     for n, s in (("high-pass", HP), ("low-pass", LP))}
    w10 = iir.hz(10.0, FS)
    for name, f in filt.items():
        d = check(f.response)
        # group delay from a numerical derivative of the phase
        gd = lambda fz: float(-np.angle(f.response(np.array([iir.hz(fz, FS) + 1e-5]))
                              / f.response(np.array([iir.hz(fz, FS) - 1e-5])))[0] / 2e-5 / FS * 1000)
        d["delay_ms"] = {fz: gd(fz) for fz in (1, 10, 30)}
        d["order"] = f.M - 1 if name == "FIR" else f.order
        d["mult"] = (f.M + 1) // 2 if name == "FIR" else f.multipliers
        res["filters"][name] = d

    # ---- part 1: the noise that is really in the recording -------------
    out = {"raw": x, **{n: f(x) for n, f in filt.items()}}
    skip = 10 * int(FS)                             # leave out the start-up transient
    spec = {}
    for name, y in out.items():
        f, P = spectrum(y[skip:])
        spec[name] = (f, P)
        base, inb = band(f, P, 0, 0.3), band(f, P, 0.6, 40)
        high, mains = band(f, P, 59, 180), band(f, P, 59.6, 60.4)
        res["real"][name] = {"baseline_mv2": base, "inband_mv2": inb, "high_mv2": high, "mains_mv2": mains,
                             "mains_uv_rms": 1000 * mains ** 0.5, "baseline_mv_rms": base ** 0.5,
                             "in_out_db": float(10 * np.log10(inb / (base + high)))}

    # ---- part 2: SNR with a known reference ----------------------------
    # Reference: the recording limited to 0.67-40 Hz by an independent
    # zero-phase SciPy filter, so it is real ECG but its noise is known.
    from scipy import signal
    sos = signal.butter(4, [0.67, 40], "bandpass", fs=FS, output="sos")
    ref = signal.sosfiltfilt(sos, x)[:60 * int(FS)]
    t = np.arange(len(ref)) / FS
    g = np.random.default_rng(466)
    drift = np.sin(2 * np.pi * 0.15 * t) + 0.6 * np.sin(2 * np.pi * 0.28 * t + 1)
    hum = np.sin(2 * np.pi * 60 * t + 0.5)
    hiss = g.normal(size=len(t))
    unit = lambda v: v / np.sqrt(np.mean(v ** 2))
    parts = {"drift": np.sqrt(0.6) * unit(drift), "hum": np.sqrt(0.3) * unit(hum), "hiss": np.sqrt(0.1) * unit(hiss)}
    noise = unit(sum(parts.values()))
    mid = slice(10 * int(FS), 50 * int(FS))
    shift = {}
    clean = {}
    for name, f in filt.items():
        clean[name] = f(ref)
        shift[name] = fir.delay if name == "FIR" else best_shift(clean[name], ref, 60)
        res["filters"][name]["shift"] = shift[name]

    def score(sig, name):
        d = shift[name]
        return snr(ref[mid], sig[mid.start + d:mid.stop + d])
    # The SNR-in values are set over the scored part of the signal.
    levels = list(range(-5, 21, 5))
    res["snr"]["in"] = levels
    for name in NAMES:
        res["snr"][name] = []
    for L in levels:
        a = np.sqrt(np.mean(ref[mid] ** 2) / np.mean(noise[mid] ** 2) / 10 ** (L / 10))
        noisy = ref + a * noise
        for name, f in filt.items():
            res["snr"][name].append(score(f(noisy), name))
        if L == 5:
            demo = noisy
    res["snr"]["no_noise"] = {n: score(clean[n], n) for n in NAMES}
    # IIR run forwards and backwards (offline only): no phase distortion
    res["snr"]["forward_backward"] = {}
    for name in NAMES[1:]:
        f = filt[name]
        y = f(f(demo)[::-1])[::-1]
        res["snr"]["forward_backward"][name] = snr(ref[mid], y[mid])

    # ---- figures -------------------------------------------------------
    f_ax = np.r_[np.linspace(0.02, 2, 900), np.linspace(2, 180, 3000)]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3), layout="constrained")
    for name, f in filt.items():
        m = 20 * np.log10(np.abs(f.response(iir.hz(f_ax, FS))) + 1e-15)
        for a in ax:
            a.plot(f_ax, m, color=COLORS[name], lw=1.4, label=name)
    for a in ax:
        a.fill_between([0.67, 40], -200, -1, color=MASK, lw=0, zorder=0)
        a.fill_between([0, 0.3], -20, 50, color=MASK, lw=0, zorder=0)
        a.fill_between([59, 180], -40, 50, color=MASK, lw=0, zorder=0)
        a.set_ylim(-80, 5)
    ax[0].set(title="Lower edge (dB)", xlim=(0, 2), xlabel="frequency (Hz)")
    ax[1].set(title="Full band (dB), forbidden areas in grey", xlim=(0, 120), xlabel="frequency (Hz)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(OUT / "case_responses.png")

    fig, ax = plt.subplots(figsize=(9.5, 2.7), layout="constrained")
    ax.semilogy(*spec["raw"], color=GREY, lw=1.4, label="recorded signal")
    ax.semilogy(*spec["FIR"], color=BLUE, lw=1.4, label="after the FIR filter")
    ax.set(title="Power per 0.2 Hz bin (mV²)", xlabel="frequency (Hz)", xlim=(0, 80), ylim=(1e-10, 1e-1))
    k = np.argmin(abs(spec["raw"][0] - 60))
    ax.annotate("60 Hz mains", (60, spec["raw"][1][k]), (65, 2e-3), arrowprops=dict(arrowstyle="-", color=GREY))
    ax.legend(loc="lower left")
    fig.savefig(OUT / "case_spectrum.png")

    fig, ax = plt.subplots(2, 1, figsize=(9.5, 3.9), layout="constrained", sharex=True)
    a, b = int(204 * FS), int(216 * FS)
    tt = np.arange(a, b) / FS
    ax[0].plot(tt, x[a:b], color=GREY, lw=1)
    ax[0].set(title="Recorded ECG (mV)")
    ax[1].plot(tt, out["FIR"][a + fir.delay:b + fir.delay], color=BLUE, lw=1)
    ax[1].set(title="After the FIR filter, delay removed (mV)", xlabel="time (s)", xlim=(204, 216))
    lim = (min(x[a:b].min(), -2) - .2, x[a:b].max() + .3)
    for q in ax:
        q.set_ylim(lim)
    fig.savefig(OUT / "case_before_after.png")

    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), layout="constrained")
    for name in NAMES:
        ax[0].plot(levels, res["snr"][name], "o-", color=COLORS[name], ms=5, label=name)
    ax[0].plot(levels, levels, color=GREY, ls="--", lw=1.2, label="no filter")
    ax[0].set(title="SNR after filtering (dB)", xlabel="SNR before filtering (dB)")
    ax[0].legend()
    # two beats from t = 12 s, noise-free input
    s0 = 12 * int(FS)
    pk = s0 + int(np.argmax(ref[s0:s0 + 400]))
    a, b = pk - 110, pk + 200
    tb = (np.arange(a, b) - pk) / FS * 1000
    ax[1].plot(tb, ref[a:b], color=GREY, lw=3, alpha=0.6, label="reference")
    for name in NAMES:
        d = shift[name]
        ax[1].plot(tb, clean[name][a + d:b + d], color=COLORS[name], lw=1.3, label=name)
    ax[1].set(title="Two beats, no noise added (mV)", xlabel="time from the peak (ms)")
    ax[1].legend(fontsize=9)
    fig.savefig(OUT / "case_snr.png")

    (OUT / "case_study.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

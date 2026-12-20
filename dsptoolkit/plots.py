"""Figures. Each function returns a Matplotlib figure."""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from .common import freq_response, db

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, GREY, MASK = "#333333", "#8a8a8a", "#e9e9e9"
matplotlib.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.7,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "legend.frameon": False,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.labelcolor": INK})


def stem(ax, n, x, title="", xlabel="n", color=BLUE):
    ax.vlines(n, 0, x, color=color, lw=1.4)
    ax.plot(n, x, "o", color=color, ms=4)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set(title=title, xlabel=xlabel)


def pole_zero(ax, poles, zeros, roc=None):
    t = np.linspace(0, 2 * np.pi, 400)
    R = 1.25 * max([1.0] + [abs(q) for q in list(poles) + list(zeros)])
    if roc is not None:
        hi = min(roc.outer, 3 * R)
        ax.fill(np.r_[hi * np.cos(t), roc.inner * np.cos(t[::-1])],
                np.r_[hi * np.sin(t), roc.inner * np.sin(t[::-1])], color="#cce3fd", lw=0, zorder=0)
    ax.plot(np.cos(t), np.sin(t), color=GREY, lw=1, ls="--")
    if len(zeros):
        ax.plot(np.real(zeros), np.imag(zeros), "o", mfc="none", mec=BLUE, ms=8, mew=1.6)
    if len(poles):
        ax.plot(np.real(poles), np.imag(poles), "x", color=ORANGE, ms=8, mew=2)
    ax.set(xlim=(-R, R), ylim=(-R, R), aspect="equal", xlabel="Re z", ylabel="Im z")


def system_figure(sys, n=30):
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), layout="constrained")
    stem(ax[0], np.arange(n), sys.impulse_response(n), "Impulse response h[n]")
    pole_zero(ax[1], sys.poles(), sys.zeros())
    ax[1].set_title("Poles (x) and zeros (o)")
    w, H = sys.frequency_response()
    ax[2].plot(w / np.pi, np.abs(H), color=BLUE)
    ax[2].set(title="Magnitude |H|", xlabel="frequency (π rad/sample)", xlim=(0, 1))
    return fig


def response_figure(sys, x, y):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), layout="constrained", sharex=True)
    stem(ax[0], np.arange(len(x)), x, "Input x[n]", color=GREY)
    stem(ax[1], np.arange(len(y)), y, "Output y[n]")
    return fig


def roc_figure(X, n=np.arange(-8, 13)):
    rocs = X.rocs()
    fig, ax = plt.subplots(2, len(rocs), figsize=(3.7 * len(rocs), 4.6), layout="constrained",
                           squeeze=False, height_ratios=[1.25, 1])
    poles = [p for p, _ in X.poles]
    num = np.trim_zeros(X.b, "b")
    zeros = list(np.roots(num)) if len(num) > 1 else []
    for j, r in enumerate(rocs):
        pole_zero(ax[0, j], poles, zeros, r)
        ax[0, j].set_title(f"ROC {r.text}")
        x = X.inverse(r, n)
        stem(ax[1, j], n, np.real(x), f"{r.sidedness}, {'stable' if r.stable else 'not stable'}")
    return fig


def dft_figure(x, N=None):
    from .spectral import dft
    X = dft(x, N)
    k = np.arange(len(X))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3), layout="constrained")
    stem(ax[0], np.arange(len(x)), np.real(x), "x[n]")
    stem(ax[1], k, np.abs(X), "|X[k]|", "k")
    ph = np.where(np.abs(X) > 1e-9 * max(np.abs(X).max(), 1e-300), np.degrees(np.angle(X)), 0)
    stem(ax[2], k, ph, "Phase of X[k] (degrees)", "k")
    return fig


def convolution_figure(res):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3), layout="constrained", sharey=True)
    L = res["linear_length"]
    stem(ax[0], np.arange(L), res["linear"], f"Linear convolution ({L} samples)")
    stem(ax[1], np.arange(res["N"]), res["circular"], f"Circular convolution, N = {res['N']}")
    bad = res["corrupted"]
    if bad:
        ax[1].vlines(bad, 0, res["circular"][bad], color=ORANGE, lw=1.6)
        ax[1].plot(bad, res["circular"][bad], "o", color=ORANGE, ms=5, label="wrapped samples")
        ax[1].legend(loc="upper left", bbox_to_anchor=(0, -0.2))
    return fig


def fir_figure(h, wk=None, Hr=None):
    w, H = freq_response(h, n=4096)
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.2), layout="constrained")
    stem(ax[0], np.arange(len(h)), h, "Coefficients h[n]")
    ax[1].plot(w / np.pi, np.abs(H), color=BLUE, label="designed filter")
    if Hr is not None:
        ax[1].plot(np.asarray(wk) / np.pi, np.abs(Hr), "o", color=ORANGE, ms=5, label="frequency samples")
        ax[1].legend()
    ax[1].set(title="Magnitude |H|", xlabel="frequency (π rad/sample)", xlim=(0, 1))
    ax[2].plot(w / np.pi, db(H), color=BLUE)
    ax[2].set(title="Magnitude (dB)", xlabel="frequency (π rad/sample)", xlim=(0, 1), ylim=(-80, 5))
    return fig


def iir_figure(filters, fs=None):
    """Responses of one or more filters that share a spec, against the mask."""
    s = filters[0].spec
    lp = s.kind == "low-pass"
    k = fs / (2 * np.pi) if fs else 1 / np.pi
    unit = "Hz" if fs else "π rad/sample"
    w = np.linspace(1e-4, np.pi, 8192)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    names = {"butter": "Butterworth", "cheby1": "Chebyshev I"}
    for f, c in zip(filters, (BLUE, ORANGE)):
        m = db(f.response(w)[1])
        for a in ax:
            a.plot(w * k, m, color=c, label=f"{names[f.family]}, N = {f.N}")
    pb = (0, s.wp * k) if lp else (s.wp * k, np.pi * k)
    sb = (s.ws * k, np.pi * k) if lp else (0, s.ws * k)
    for a in ax:
        a.fill_between(pb, -300, -s.Ap, color=MASK, lw=0, zorder=0)
        a.fill_between(sb, -s.As, 50, color=MASK, lw=0, zorder=0)
        a.set_xlabel(f"frequency ({unit})")
    ax[0].set(title="Magnitude (dB), forbidden areas in grey", ylim=(-2.2 * s.As, 6), xlim=(0, np.pi * k))
    lo, hi = (0, 1.15 * s.wp * k) if lp else (0.85 * s.wp * k, min(np.pi * k, 3 * s.wp * k))
    ax[1].set(title="Passband detail", ylim=(-2.2 * s.Ap, 0.5 * s.Ap), xlim=(lo, hi))
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    return fig

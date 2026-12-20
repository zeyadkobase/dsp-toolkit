"""Module 4 - FIR Designer: linear-phase filters by frequency sampling."""
import numpy as np
from .common import freq_response


def sample_frequencies(M, alpha=0.0):
    """Design frequencies w_k = 2 pi (k + alpha) / M inside 0..pi."""
    w = 2 * np.pi * (np.arange(M) + alpha) / M
    return w[w <= np.pi + 1e-12]


def frequency_sampling(Hr, M, alpha=0.0):
    """Symmetric h[n], n = 0..M-1, whose amplitude equals Hr[k] at w_k.

    h[n] = (1/M) [ Hr(0) + 2 sum_{0<w_k<pi} Hr(w_k) cos(w_k (n - (M-1)/2))
                   + Hr(pi) cos(pi (n - (M-1)/2)) ]
    alpha = 0 starts the samples at w = 0, alpha = 0.5 at w = pi/M.
    """
    if alpha not in (0, 0.5):
        raise ValueError("alpha must be 0 or 0.5")
    w = sample_frequencies(M, alpha)
    Hr = np.asarray(Hr, float)
    if len(Hr) != len(w):
        raise ValueError(f"M = {M}, alpha = {alpha} needs {len(w)} samples, got {len(Hr)}")
    if M % 2 == 0 and abs(w[-1] - np.pi) < 1e-12 and Hr[-1] != 0:
        raise ValueError("an even-length symmetric filter always has Hr(pi) = 0")
    n = np.arange(M) - (M - 1) / 2
    h = np.zeros(M)
    for wk, A in zip(w, Hr):
        single = wk < 1e-12 or abs(wk - np.pi) < 1e-12
        h += (1 if single else 2) * A * np.cos(wk * n)
    return h / M


def samples_from_bands(M, passbands, transition=(), alpha=0.0):
    """1 inside the passbands [(w1, w2), ...], 0 elsewhere.

    transition: values placed on the stopband samples next to each band edge,
    nearest first, e.g. (0.4,).
    """
    w = sample_frequencies(M, alpha)
    eps = 1e-9
    ones = np.zeros(len(w), bool)
    for lo, hi in passbands:
        ones |= (w >= lo - eps) & (w <= hi + eps)
    Hr = ones.astype(float)
    for i in range(1, len(w)):
        if ones[i] != ones[i - 1]:
            step, start = (1, i) if ones[i - 1] else (-1, i - 1)
            for j, t in enumerate(transition):
                k = start + step * j
                if 0 <= k < len(w) and not ones[k]:
                    Hr[k] = max(Hr[k], t)
    if M % 2 == 0 and alpha == 0:
        Hr[-1] = 0.0
    return Hr


def linear_phase_type(h, tol=1e-9):
    """'I', 'II', 'III', 'IV', or None when h has no exact symmetry."""
    h = np.asarray(h, float)
    t = tol * np.max(np.abs(h))
    if np.all(np.abs(h - h[::-1]) < t):
        return "I" if len(h) % 2 else "II"
    if np.all(np.abs(h + h[::-1]) < t):
        return "III" if len(h) % 2 else "IV"
    return None


def classify(b, a=(1.0,), n=4096):
    """Name the filter type from its magnitude response, and say why.

    Frequencies within 3 dB of the peak are passband. The type then follows
    from whether w = 0 and w = pi are passed.
    """
    w, H = freq_response(b, a, n)
    m = np.abs(H) / np.max(np.abs(H))
    p = m >= 1 / np.sqrt(2)
    edges = np.nonzero(np.diff(p.astype(int)))[0]
    cut = [float((w[i] + w[i + 1]) / 2 / np.pi) for i in edges]
    lo, hi, nc = bool(p[0]), bool(p[-1]), len(cut)
    if nc == 0:
        kind = "all-pass"
    elif nc == 1:
        kind = "low-pass" if lo else "high-pass"
    elif nc == 2:
        kind = "band-stop" if lo else "band-pass"
    else:
        kind = "multi-band"
    why = (f"|H| relative to its peak is {m[0]:.3f} at w = 0 and {m[-1]:.3f} at w = pi; "
           + (f"3 dB edges at {', '.join(f'{c:.3f}' for c in cut)} pi rad/sample"
              if cut else "it never drops 3 dB below the peak"))
    return {"type": kind, "edges_pi": cut, "dc": float(m[0]), "nyquist": float(m[-1]),
            "why": why, "passes_dc": lo, "passes_nyquist": hi}


def multiplier_count(h):
    """(direct form, folded linear-phase form)."""
    M = len(h)
    return M, (M + 1) // 2 if linear_phase_type(h) else M


def draw_flow_graph(h, folded=True, ax=None, digits=4):
    """Signal flow graph. Every node adds the branches that enter it.

    folded=True uses the symmetry h[n] = +-h[M-1-n]: the input runs along the
    top delay line and back along the second one, samples that share a
    coefficient are added first, and only about M/2 multipliers remain.
    """
    import matplotlib.pyplot as plt
    h = np.asarray(h, float)
    M, kind = len(h), linear_phase_type(h)
    folded = bool(folded and kind)
    taps = (M + 1) // 2 if folded else M
    if taps > 10:
        raise ValueError("the flow graph is only readable up to 10 columns")
    if ax is None:
        _, ax = plt.subplots(figsize=(1.5 * taps + 1.8, 4.4 if folded else 2.9))
    ink, blue = "#333333", "#257de0"

    def branch(p, q, label=None, at=0.5, off=(0, 0.17), color=ink, ha="center"):
        p, q = np.array(p, float), np.array(q, float)
        ax.plot(*zip(p, q), color=color, lw=1.2, zorder=1, solid_capstyle="round")
        ax.annotate("", p + 0.58 * (q - p), p + 0.50 * (q - p), zorder=2,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, mutation_scale=12))
        if label:
            x, y = p + at * (q - p) + off
            ax.text(x, y, label, ha=ha, va="center", fontsize=9, color=ink)

    def node(*pts):
        for p in pts:
            ax.plot(*p, "o", ms=6, color="white", mec=ink, mew=1.2, zorder=3)

    dx, dly = 1.9, "$z^{-1}$"
    T = [(i * dx, 3.2) for i in range(taps)]
    if folded:
        pairs = M // 2
        R = [(i * dx, 2.2) for i in range(pairs)]
        S = [(i * dx + 0.65, 1.3) for i in range(taps)]
    else:
        pairs, R, S = 0, [], [(i * dx, 3.2) for i in range(taps)]
    base = 0.0 if folded else 1.7
    O = [(s[0], base) for s in S]

    branch((-1.0, 3.2), T[0])
    ax.text(-1.08, 3.2, "x[n]", ha="right", va="center", fontsize=10.5)
    for i in range(taps - 1):
        branch(T[i], T[i + 1], dly)
        branch(O[i], O[i + 1])
    if folded:
        branch(T[-1], R[-1], dly, off=(0.12, -0.12) if M % 2 else (-0.28, 0))
        for i in range(pairs - 1):
            branch(R[i + 1], R[i], dly)
        for i in range(taps):
            branch(T[i], S[i])
            if i < pairs:
                branch(R[i], S[i], "-1" if kind in ("III", "IV") else None, off=(-0.16, -0.05))
        node(*R)
    for i in range(taps):
        branch(S[i], O[i], f"h[{i}] = {h[i]:.{digits}g}", at=0.5 if folded else 0.45,
               off=(0.08, 0), color=blue, ha="left")
    branch(O[-1], (O[-1][0] + 1.1, base))
    ax.text(O[-1][0] + 1.18, base, "y[n]", ha="left", va="center", fontsize=10.5)
    node(*T, *S, *O)
    ax.set_xlim(-1.8, O[-1][0] + 1.9)
    ax.set_ylim(base - 0.3, 3.6)
    ax.axis("off")
    return ax

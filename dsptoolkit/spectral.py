"""Module 3 - Spectral Module: DFT, circular and linear convolution."""
import numpy as np


def dft_matrix(N):
    """W[k, n] = exp(-j 2 pi k n / N).  k*n is reduced mod N to keep rounding small."""
    k = np.arange(N)
    return np.exp(-2j * np.pi * (np.outer(k, k) % N) / N)


def _fit(x, N):
    x = np.asarray(x)
    if N is None or N == len(x):
        return x
    if N < len(x):
        raise ValueError(f"N = {N} is shorter than the signal ({len(x)}); this would lose samples")
    return np.pad(x, (0, N - len(x)))


def dft(x, N=None):
    """N-point DFT by matrix multiplication (zero padded if N > len(x))."""
    x = _fit(x, N)
    return dft_matrix(len(x)) @ x


def idft(X):
    X = np.asarray(X)
    return dft_matrix(len(X)).conj() @ X / len(X)


def dft_table(x, N=None):
    """Text table of k, X[k], magnitude and phase."""
    X = dft(x, N)
    rows = ["  k        Re         Im      |X[k]|   phase (deg)"]
    for k, v in enumerate(X):
        ph = np.degrees(np.angle(v)) if abs(v) > 1e-9 else 0.0
        re, im = (0.0 if abs(q) < 5e-10 else q for q in (v.real, v.imag))
        rows.append(f"{k:3d} {re:10.4f} {im:10.4f} {abs(v):10.4f} {ph:12.2f}")
    return "\n".join(rows)


def linear_convolution(x, h):
    """y[n] = sum_k x[k] h[n-k], written out directly."""
    x, h = np.asarray(x), np.asarray(h)
    y = np.zeros(len(x) + len(h) - 1, dtype=np.result_type(x, h, float))
    for k, xk in enumerate(x):
        y[k:k + len(h)] += xk * h
    return y


def circulant(h, N):
    """Matrix C with C[n, k] = h[(n - k) mod N], so that y = C x."""
    h = _fit(h, N)
    n = np.arange(N)
    return h[(n[:, None] - n[None, :]) % N]


def circular_convolution(x, h, N=None):
    """N-point circular convolution in the time domain."""
    N = N or max(len(x), len(h))
    return circulant(h, N) @ _fit(x, N)


def circular_convolution_dft(x, h, N=None):
    """The same result through the DFT: y = IDFT{ X[k] H[k] }."""
    N = N or max(len(x), len(h))
    y = idft(dft(x, N) * dft(h, N))
    return y.real if np.isrealobj(x) and np.isrealobj(h) else y


def alias(y, N):
    """Wrap a sequence with period N: sum_r y[n + rN]."""
    out = np.zeros(N, dtype=np.asarray(y).dtype)
    for n, v in enumerate(y):
        out[n % N] += v
    return out


def compare_convolutions(x, h, N=None):
    """Circular against linear convolution, and the wrapped samples."""
    L = len(x) + len(h) - 1
    N = N or max(len(x), len(h))
    lin = linear_convolution(x, h)
    return {"N": N, "linear_length": L, "linear": lin,
            "circular": circular_convolution(x, h, N),
            "circular_dft": circular_convolution_dft(x, h, N),
            "linear_aliased": alias(lin, N),
            "corrupted": list(range(max(0, min(L - N, N)))),
            "equal_to_linear": N >= L}

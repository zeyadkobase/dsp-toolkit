"""Command line: python -m dsptoolkit <command> ...   (add -h for help)"""
import argparse
import json
import re
import sys
import numpy as np
from . import fir_designer as fir, iir_designer as iir, spectral as sp
from .common import fmt
from .system_engine import LTISystem
from .z_explorer import ZTransform


def number(t):
    """'0.5', '1/3' or '0.2pi'."""
    t = t.strip().lower()
    k = np.pi if t.endswith("pi") else 1.0
    t = t.removesuffix("pi") or "1"
    if "/" in t:
        p, q = t.split("/")
        return k * float(p) / float(q)
    return k * float(t)


def numbers(t):
    return [number(v) for v in re.split(r"[,\s]+", t.strip()) if v]


def show(values):
    return "{" + ", ".join(fmt(v) for v in values) + "}"


def cmd_system(a):
    if a.eq:
        s = LTISystem.from_equation(a.eq)
    elif a.diagram:
        with open(a.diagram) as f:
            d = json.load(f)
        s = LTISystem.from_block_diagram(d["blocks"], d["output"], d.get("input", "x"))
    elif a.b:
        s = LTISystem(a.b, a.a)
    else:
        raise ValueError("give --eq, --diagram or --b")
    print(s.describe())
    print("h[n] =", show(s.impulse_response(a.n)))
    from . import plots
    if a.exp is None:
        return plots.system_figure(s)
    Y = s.exponential_response(a.exp, a.init)
    x = a.exp ** np.arange(a.n)
    y = s.respond(x, a.init)
    closed = Y.inverse(Y.rocs()[0], np.arange(a.n))
    print(f"\nInput x[n] = ({a.exp:g})^n u[n]" + (f", y[-1], y[-2], ... = {a.init}" if a.init else ""))
    print("recursion   y[n] =", show(y))
    print("z-transform y[n] =", Y.formula(Y.rocs()[0]))
    print(f"largest difference between the two: {np.max(np.abs(y - closed)):.2e}")
    return plots.response_figure(s, x, y)


def cmd_ztrans(a):
    X = (ZTransform.from_z_powers if a.z_powers else ZTransform)(a.b, a.a)
    print(X.describe())
    from . import plots
    return plots.roc_figure(X)


def cmd_dft(a):
    print(sp.dft_table(a.x, a.N))
    print(f"largest difference from numpy.fft: {np.max(np.abs(sp.dft(a.x, a.N) - np.fft.fft(a.x, a.N))):.2e}")
    from . import plots
    return plots.dft_figure(a.x, a.N)


def cmd_conv(a):
    r = sp.compare_convolutions(a.x, a.h, a.N)
    print(f"linear   ({r['linear_length']} samples):", show(r["linear"]))
    print(f"circular (N = {r['N']}):", show(r["circular"]))
    print("circular through the DFT:", show(np.round(r["circular_dft"], 10)))
    print("linear wrapped mod N    :", show(r["linear_aliased"]))
    print("circular = linear" if r["equal_to_linear"]
          else f"samples changed by wrapping: n = {r['corrupted']} (need N >= {r['linear_length']})")
    from . import plots
    return plots.convolution_figure(r)


def cmd_fir(a):
    if a.classify:
        h, wk, Hr = np.array(a.classify), None, None
    else:
        if not a.M or not (a.Hr or a.bands):
            raise ValueError("give --M with --Hr or --bands, or use --classify")
        wk = fir.sample_frequencies(a.M, a.alpha)
        bands = [tuple(numbers(b)) for b in a.bands.split(";")] if a.bands else None
        Hr = a.Hr if a.Hr else fir.samples_from_bands(a.M, bands, a.transition, a.alpha)
        h = fir.frequency_sampling(Hr, a.M, a.alpha)
        print("Hr(w_k) =", show(Hr))
    print("h[n] =", show(h))
    print("linear phase type:", fir.linear_phase_type(h) or "none", f"(delay {(len(h) - 1) / 2:g} samples)")
    c = fir.classify(h)
    print(f"filter type: {c['type']}  because {c['why']}")
    print("multipliers: direct {}, folded {}".format(*fir.multiplier_count(h)))
    if a.graph:
        fir.draw_flow_graph(h, folded=not a.direct).figure.savefig(a.graph)
        print("flow graph saved to", a.graph)
    from . import plots
    return plots.fir_figure(h, wk, Hr)


def cmd_iir(a):
    if a.fs:
        s = iir.Spec(iir.hz(a.wp, a.fs), iir.hz(a.ws, a.fs), a.Ap, a.As)
    else:
        s = iir.Spec(a.wp, a.ws, a.Ap, a.As)
    print(f"{s.kind}: wp = {s.wp / np.pi:.4g} pi, ws = {s.ws / np.pi:.4g} pi, Ap = {s.Ap} dB, As = {s.As} dB")
    print(f"prewarped (T = {s.T:g}): Omega_p = {iir.prewarp(s.wp):.5g}, Omega_s = {iir.prewarp(s.ws):.5g} rad/s")
    out = []
    for fam, order, name in (("butter", iir.butterworth_order, "Butterworth"),
                             ("cheby1", iir.chebyshev_order, "Chebyshev I")):
        exact, N = order(s)
        f = iir.design(s, fam)
        c = f.check()
        out.append(f)
        print(f"\n{name}: order {exact:.4f} -> N = {N}")
        print(f"  passband loss {c['passband_loss_db']:.3f} dB ({'ok' if c['pass_ok'] else 'FAIL'}), "
              f"stopband attenuation {c['stopband_att_db']:.2f} dB ({'ok' if c['stop_ok'] else 'FAIL'}), "
              f"{'stable' if c['stable'] else 'UNSTABLE'}")
        print("  sections [b0 b1 b2 | 1 a1 a2]:")
        for r in f.sos:
            print("   ", " ".join(f"{v:12.6g}" for v in r))
    from . import plots
    return plots.iir_figure(out, a.fs)


def main(argv=None):
    p = argparse.ArgumentParser(prog="dsptoolkit", description="ECE466 DSP toolkit")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, text):
        q = sub.add_parser(name, help=text, description=text)
        q.add_argument("--plot", metavar="FILE", help="save the figure (png, pdf, svg)")
        q.set_defaults(fn=fn)
        return q

    q = add("system", cmd_system, "H(z), h[n] and the response to an exponential")
    q.add_argument("--eq", help="e.g. 'y[n] = 0.5 y[n-1] + x[n]'")
    q.add_argument("--diagram", help="JSON file that describes a block diagram")
    q.add_argument("--b", type=numbers)
    q.add_argument("--a", type=numbers, default=[1.0])
    q.add_argument("--exp", type=number, metavar="ALPHA", help="input alpha^n u[n]")
    q.add_argument("--init", type=numbers, default=[], help="y[-1], y[-2], ...")
    q.add_argument("--n", type=int, default=12)

    q = add("ztrans", cmd_ztrans, "partial fractions and every possible x[n]")
    q.add_argument("--b", type=numbers, required=True)
    q.add_argument("--a", type=numbers, required=True)
    q.add_argument("--z-powers", action="store_true", help="coefficients are in descending powers of z")

    q = add("dft", cmd_dft, "N-point DFT table")
    q.add_argument("--x", type=numbers, required=True)
    q.add_argument("--N", type=int)

    q = add("conv", cmd_conv, "circular against linear convolution")
    q.add_argument("--x", type=numbers, required=True)
    q.add_argument("--h", type=numbers, required=True)
    q.add_argument("--N", type=int)

    q = add("fir", cmd_fir, "frequency-sampling FIR design and classification")
    q.add_argument("--M", type=int, help="filter length")
    q.add_argument("--Hr", type=numbers, help="amplitude samples from w = 0 to pi")
    q.add_argument("--bands", help="passbands, e.g. '0,0.3pi' or '0.2pi,0.4pi;0.7pi,0.8pi'")
    q.add_argument("--transition", type=numbers, default=[])
    q.add_argument("--alpha", type=float, default=0.0, choices=(0.0, 0.5))
    q.add_argument("--classify", type=numbers, metavar="H", help="only analyse these coefficients")
    q.add_argument("--graph", metavar="FILE", help="save the signal flow graph")
    q.add_argument("--direct", action="store_true", help="draw the direct form, not the folded one")

    q = add("iir", cmd_iir, "Butterworth and Chebyshev I by bilinear transformation")
    q.add_argument("--wp", type=number, required=True, help="passband edge (0.2pi, or Hz with --fs)")
    q.add_argument("--ws", type=number, required=True)
    q.add_argument("--Ap", type=float, default=1.0)
    q.add_argument("--As", type=float, default=40.0)
    q.add_argument("--fs", type=float)

    a = p.parse_args(argv)
    if a.plot or getattr(a, "graph", None):
        import matplotlib
        matplotlib.use("Agg")
    try:
        fig = a.fn(a)
        if a.plot:
            fig.savefig(a.plot)
            print("figure saved to", a.plot)
    except (ValueError, OSError) as e:
        print("error:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

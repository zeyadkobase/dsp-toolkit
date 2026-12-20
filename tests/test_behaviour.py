"""Error handling, edge cases, figures and the command line."""
import json
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
from dsptoolkit.__main__ import main
from dsptoolkit.system_engine import LTISystem
from dsptoolkit.z_explorer import ZTransform
from dsptoolkit import spectral as sp, fir_designer as fir, iir_designer as iir


def test_equation_parser():
    s = LTISystem.from_equation("2y[n] - y[n-1] = 4*x[n] - 1/2 x[n-2]")
    assert np.allclose(s.b, [2, 0, -0.25]) and np.allclose(s.a, [1, -0.5])


@pytest.mark.parametrize("bad", ["y[n] + x[n]", "y[n] = x[n+1]", "y[n] = 2x[n] x[n-1]", "y[n-1] = x[n]", "y[n] = sin(n)"])
def test_bad_equations_are_rejected(bad):
    with pytest.raises(ValueError):
        LTISystem.from_equation(bad)


def test_block_diagram_errors():
    with pytest.raises(ValueError, match="delay-free"):
        LTISystem.from_block_diagram({"y": ("add", ["x", "g"]), "g": ("gain", "y", 0.5)}, "y")
    with pytest.raises(ValueError, match="never defined"):
        LTISystem.from_block_diagram({"y": ("add", ["x", "q"])}, "y")


def test_block_diagram_equals_simulated_diagram():
    """Nested loops: simulate the diagram sample by sample and compare."""
    s = LTISystem.from_block_diagram({
        "e": ("add", ["x", "-f"]), "a": ("add", ["e", "p"]), "d1": ("delay", "a"),
        "p": ("gain", "d1", 0.6), "d2": ("delay", "d1", 2), "f": ("gain", "d2", 0.3),
        "y": ("add", ["a", "d2"])}, "y")
    x = np.random.default_rng(0).normal(size=60)
    a, y = np.zeros(63), np.zeros(60)
    for n in range(60):
        d1, d2 = a[n - 1 + 3], a[n - 3 + 3]
        a[n + 3] = x[n] - 0.3 * d2 + 0.6 * d1
        y[n] = a[n + 3] + d2
    assert np.allclose(s.respond(x), y)


def test_roc_properties():
    X = ZTransform([1], np.convolve([1, -0.5], [1, -2]))
    assert [(r.causal, r.stable) for r in X.rocs()] == [(True, False), (False, True), (False, False)]
    on_circle = ZTransform([1], [1, -1])
    assert not any(r.stable for r in on_circle.rocs())


def test_inverse_sums_back_to_X():
    """sum x[n] z^-n must give X(z) at a point inside each ROC."""
    X = ZTransform([1, 0.3, -0.2], np.convolve([1, -1, 0.5], [1, -3, 2.25]))
    n = np.arange(-400, 401)
    for r in X.rocs():
        rad = np.sqrt(r.inner * r.outer) if 0 < r.inner and np.isfinite(r.outer) else (r.inner * 1.5 or r.outer / 1.5)
        z = rad * np.exp(0.7j)
        x = X.inverse(r, n).astype(complex)
        s = sum(v * np.exp(-k * np.log(z)) for k, v in zip(n, x) if v != 0)
        assert abs(s - X(z)) < 1e-6 * abs(X(z))


def test_advance_makes_signal_noncausal():
    X = ZTransform.from_z_powers([1, 0, 0], [1, -0.5])         # z^2 / (z - 0.5)
    r = X.rocs()[0]
    assert not r.causal and "infinity" in r.text
    assert np.allclose(X.inverse(r, [-2, -1, 0, 1]), [0, 1, 0.5, 0.25])


def test_spectral_rules():
    x = np.random.default_rng(1).normal(size=32)
    assert np.isclose(np.sum(x ** 2), np.sum(np.abs(sp.dft(x)) ** 2) / 32)           # Parseval
    lin = sp.linear_convolution(x[:7], x[:5])
    for N in range(7, 14):
        assert np.allclose(sp.alias(lin, N), sp.circular_convolution(x[:7], x[:5], N))
    with pytest.raises(ValueError):
        sp.dft(x, 8)


def test_fir_rules():
    with pytest.raises(ValueError):
        fir.frequency_sampling([1, 1, 1], 4)                 # Hr(pi) must be 0 for even M
    h = fir.frequency_sampling(fir.samples_from_bands(41, [(0.3 * np.pi, 0.6 * np.pi)], (0.4,)), 41)
    assert fir.classify(h)["type"] == "band-pass" and fir.multiplier_count(h) == (41, 21)


@pytest.mark.parametrize("h", [[1, 2, 1], [1, 2, 2, 1], [1, 0, -1], [1, 2, -2, -1], [1, 2, 3]])
def test_flow_graphs_draw(h):
    import matplotlib.pyplot as plt
    for folded in (True, False):
        fir.draw_flow_graph(h, folded)
    plt.close("all")


@pytest.mark.parametrize("args", [(1, 1, 1, 20), (1, 4, 1, 20), (1, 2, 20, 1)])
def test_bad_specs(args):
    with pytest.raises(ValueError):
        iir.Spec(*args)


def test_command_line(tmp_path, capsys):
    f = str(tmp_path / "f.png")
    d = tmp_path / "d.json"
    d.write_text(json.dumps({"output": "y", "blocks": {"y": ["add", ["x", "g"]], "d": ["delay", "y"], "g": ["gain", "d", 0.5]}}))
    for cmd in (["system", "--eq", "y[n]=0.5y[n-1]+x[n]", "--exp", "1/3", "--init", "2", "--plot", f],
                ["system", "--diagram", str(d)],
                ["ztrans", "--b", "1", "--a", "1,-1.5,0.5", "--plot", f],
                ["dft", "--x", "0,1,2,3", "--N", "8", "--plot", f],
                ["conv", "--x", "1,2,3,4", "--h", "1,1,1", "--plot", f],
                ["fir", "--M", "9", "--bands", "0,0.3pi", "--graph", f, "--plot", f],
                ["iir", "--wp", "0.2pi", "--ws", "0.3pi", "--As", "15", "--plot", f],
                ["iir", "--wp", "40", "--ws", "59", "--fs", "360"]):
        assert main(cmd) == 0, capsys.readouterr().err
    assert main(["system", "--eq", "nonsense"]) == 2

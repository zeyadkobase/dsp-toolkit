"""Example figure for every module (used in the report). Writes to results/."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from dsptoolkit import plots, spectral as sp, fir_designer as fir, iir_designer as iir
from dsptoolkit.system_engine import LTISystem
from dsptoolkit.z_explorer import ZTransform

out = Path(__file__).parent / "results"
out.mkdir(exist_ok=True)

plots.system_figure(LTISystem.from_equation("y[n] = 3/4 y[n-1] - 1/8 y[n-2] + x[n] + 2 x[n-1]"), 16).savefig(out / "system.png")
plots.roc_figure(ZTransform([1], np.convolve([1, -1, 0.25], [1, -2])), np.arange(-6, 7)).savefig(out / "roc.png")
plots.convolution_figure(sp.compare_convolutions([1, 2, 3, 4], [1, 1, 1], 4)).savefig(out / "convolution.png")
plots.dft_figure([0, 1, 2, 3]).savefig(out / "dft.png")
Hr = [1, 1, 1, 1, 0.4, 0, 0, 0]
h = fir.frequency_sampling(Hr, 15)
plots.fir_figure(h, fir.sample_frequencies(15), Hr).savefig(out / "fir.png")
fir.draw_flow_graph(h, digits=3).figure.savefig(out / "flow_graph.png")
s = iir.Spec(0.2 * np.pi, 0.3 * np.pi, 1, 15)
plots.iir_figure([iir.design(s, "butter"), iir.design(s, "cheby1")]).savefig(out / "iir.png")
print("figures written to", out)

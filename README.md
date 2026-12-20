# Digital Filter Design & Spectral Analysis Toolkit

ECE466 Digital Signal Processing, Fall 2026, individual project.

Five modules for the main topics of the course, each usable from the command line or a notebook:

| Module | File | What it does |
|---|---|---|
| System Engine | `dsptoolkit/system_engine.py` | Difference equation or block diagram to H(z), h[n], response to an exponential |
| Z-Transform Explorer | `dsptoolkit/z_explorer.py` | Partial fractions (repeated and complex poles too), every ROC and its x[n] |
| Spectral Module | `dsptoolkit/spectral.py` | DFT matrix, circular and linear convolution |
| FIR Designer | `dsptoolkit/fir_designer.py` | Linear-phase frequency sampling, signal flow graph, filter type |
| IIR Designer | `dsptoolkit/iir_designer.py` | Butterworth and Chebyshev I order and design, bilinear transformation |

The modules use NumPy only. SciPy is used to check them, and to build the reference signal in the case study.

## Install

Python 3.10 or newer.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Reproduce every result

    python -m pytest                          # all tests
    python make_validation_table.py           # results/validation_table.csv and .md
    python make_figures.py                    # one figure per module
    python case_study/run_case_study.py       # case study figures and case_study.json
    python case_study/filters.py              # optional, a minute or two: FIR length search

Everything is written to `results/`. The random numbers have fixed seeds.

## Command line

    python -m dsptoolkit system --eq "y[n] = 0.5 y[n-1] + x[n]" --exp 1/4 --init 4
    python -m dsptoolkit system --diagram docs/example_diagram.json --plot system.png
    python -m dsptoolkit ztrans --b 1 --a=1,-1.5,0.5 --plot roc.png
    python -m dsptoolkit dft --x 0,1,2,3 --N 8
    python -m dsptoolkit conv --x 1,2,3,4 --h 1,1,1 --N 4
    python -m dsptoolkit fir --M 15 --Hr 1,1,1,1,0.4,0,0,0 --graph flow.png --plot fir.png
    python -m dsptoolkit fir --classify=-0.25,0.5,-0.25
    python -m dsptoolkit iir --wp 0.2pi --ws 0.3pi --Ap 1 --As 15 --plot iir.png
    python -m dsptoolkit iir --wp 40 --ws 59 --fs 360 --Ap 1 --As 40

Coefficients are in ascending powers of z^-1. Add `--z-powers` to `ztrans` for descending powers of z.
If a list starts with a minus sign, write it with `=`, as in `--classify=-0.25,...`.

`demo.ipynb` runs all five modules and is what the live demo uses.

## Data

`case_study/ecg_record208.npz` is a 5-minute ECG at 360 Hz: minutes 19:35 to 24:35 of record 208, lead MLII,
MIT-BIH Arrhythmia Database, as distributed by `scipy.datasets.electrocardiogram`.
Moody GB, Mark RG, *The impact of the MIT-BIH Arrhythmia Database*, IEEE Eng in Med and Biol 20(3):45-50, 2001, doi:10.13026/C2F305.
Goldberger AL et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23):e215-e220, 2000.

## Tests

`tests/cases.py` has the 21 hand-solved cases, with the working in `docs/hand_solutions.md`.
`tests/references.py` has the comparisons with SciPy and NumPy. `tests/test_behaviour.py` covers errors and edge cases.

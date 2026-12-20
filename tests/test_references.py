import pytest
from references import REFERENCES, random_specs
from dsptoolkit import iir_designer as iir


@pytest.mark.parametrize("r", REFERENCES, ids=[r[3].__name__ for r in REFERENCES])
def test_matches_reference(r):
    assert r[3]() < r[4]


def test_every_design_meets_its_spec():
    for s in random_specs(60, 11):
        for fam in ("butter", "cheby1"):
            for match in ("passband", "stopband") if fam == "butter" else ("passband",):
                c = iir.design(s, fam, match=match).check(2000)
                assert c["pass_ok"] and c["stop_ok"] and c["stable"]


def test_T_has_no_effect_on_the_result():
    import numpy as np
    for fam in ("butter", "cheby1"):
        f1 = iir.design(iir.Spec(0.6, 1.1, 1, 30, T=1), fam)
        f2 = iir.design(iir.Spec(0.6, 1.1, 1, 30, T=0.01), fam)
        assert f1.N == f2.N and np.allclose(f1.sos, f2.sos)

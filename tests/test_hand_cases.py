from collections import Counter
import pytest
from cases import CASES, error


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_hand_case(c):
    assert error(c) < c["tol"]


def test_at_least_three_cases_per_module():
    count = Counter(c["module"] for c in CASES)
    assert len(count) == 5 and min(count.values()) >= 3

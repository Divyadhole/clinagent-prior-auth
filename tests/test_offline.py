"""Offline tests: no API keys needed."""
import random

from clinagent.criteria import CRITERIA, decide
from eval.stats import bootstrap_ci, mcnemar_exact
from data.gen_cases import MIX, make_case


def test_cases_have_consistent_gold():
    rng = random.Random(0)
    for svc in CRITERIA:
        for i, d in enumerate(MIX):
            c = make_case(svc, d, rng, i)
            assert set(c["gold_criteria"]) == set(CRITERIA[svc])
            assert c["gold_decision"] == decide(c["gold_criteria"])


def test_stats():
    a = [True] * 8 + [False] * 2
    b = [False] * 8 + [True] * 2
    assert mcnemar_exact(a, b)["p_value"] < 0.2
    lo, hi = bootstrap_ci(a)
    assert lo <= 0.8 <= hi

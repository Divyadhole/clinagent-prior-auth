import numpy as np
from scipy.stats import binomtest


def mcnemar_exact(a: list[bool], b: list[bool]) -> dict:
    """Paired exact McNemar test on per-case success of two systems."""
    b01 = sum(x and not y for x, y in zip(a, b))  # a right, b wrong
    b10 = sum(y and not x for x, y in zip(a, b))
    n = b01 + b10
    p = 1.0 if n == 0 else binomtest(min(b01, b10), n, 0.5).pvalue
    return {"a_only": b01, "b_only": b10, "p_value": p}


def bootstrap_ci(x: list[bool], n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(x, dtype=float)
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    means = rng.choice(arr, size=(n, len(arr))).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

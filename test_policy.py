import numpy as np
import pytest
from run import pick, pseudo_outcome, trial, interval, compare


def test_budget_and_ties():
    assert pick([2, 3, 3, 1], 1).tolist() == [False, True, False, False]
    with pytest.raises(ValueError):
        pick([1], 2)


def test_incremental_conversions():
    z = pseudo_outcome(np.array([1, 0, 1, 0]), np.array([1, 1, 1, 0]), 0.5)
    assert z.sum() == 2
    assert interval(z - z) == (0, 0, 0)


def test_holdout():
    n, k, rows = compare(*trial(3000))
    assert n == 1200 and k == 240
    assert rows["Uplift minus response"][0] == pytest.approx(
        rows["Uplift"][0] - rows["Response"][0]
    )


def test_sorted_file_retains_both_arms(tmp_path):
    import pandas as pd
    from run import load

    data = pd.DataFrame({f"f{i}": np.arange(20) for i in range(12)})
    data["treatment"] = [0] * 10 + [1] * 10
    data["conversion"] = [1, 0] * 10
    data["exposure"] = data.conversion
    path = tmp_path / "example.csv"
    data.to_csv(path, index=False)
    x, t, y = load(path)
    assert x.shape == (20, 12)
    assert y[t == 0].sum() == y[t == 1].sum() == 5


def test_qini_is_centered_and_preserves_rank():
    from run import gains

    frac, curves, a, q, aci, qci = gains(
        {"first": np.array([2, 1]), "last": np.array([1, 2])}, np.array([2.0, 0]), 40
    )
    assert np.allclose(a, [0.75, 0.25]) and np.allclose(q, [0.25, -0.25])
    assert np.allclose(curves[[0, -1]], 0)
    assert np.all(aci[0] <= aci[1]) and np.all(qci[0] <= qci[1])

"""Compare fixed-budget contact lists using randomized holdout outcomes."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


def trial(n=60000, seed=19):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    t = rng.binomial(1, 0.6, n)
    # Frequent shoppers convert without an offer. Price-sensitive shoppers may switch.
    base = expit(-2.8 + 1.5 * x[:, 0])
    lift = 0.18 * (x[:, 1] > 0.5) * (x[:, 0] < 0.3) * (1 - base)
    return x, t, rng.binomial(1, base + t * lift)


def load(path, include_visits=False):
    # Independent priorities give every row the same chance, regardless of file order.
    rng = np.random.default_rng(924)
    kept = None
    for chunk in pd.read_csv(path, chunksize=250000):
        chunk["_priority"] = rng.random(len(chunk))
        kept = pd.concat([kept, chunk], ignore_index=True).nsmallest(
            500000, "_priority"
        )
    if kept is None or kept.empty:
        raise ValueError("Empty trial")
    d = kept.reset_index(drop=True)
    x = d[[f"f{i}" for i in range(12)]].to_numpy()
    t = d.treatment.to_numpy()
    y = d.conversion.to_numpy()
    if not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary treatment and conversion")
    values = x, t.astype(int), y.astype(int)
    if include_visits:
        if not d.visit.isin([0, 1]).all():
            raise ValueError("Expected binary visits")
        return (*values, d.visit.to_numpy(dtype=int))
    return values


def pick(score, budget):
    if not 0 < budget <= len(score) or not np.isfinite(score).all():
        raise ValueError("Invalid budget or scores")
    chosen = np.zeros(len(score), dtype=bool)
    chosen[np.argsort(-np.asarray(score), kind="stable")[:budget]] = True
    return chosen


def pseudo_outcome(t, y, e):
    if not 0 < e < 1 or not np.isin(t, [0, 1]).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("A binary randomized trial with two arms is required")
    return y * (t / e - (1 - t) / (1 - e))


def interval(z):
    """Approximate total and interval conditional on the trained policy."""
    half = 1.96 * z.std(ddof=1) * np.sqrt(len(z))
    return z.sum(), z.sum() - half, z.sum() + half


def estimate(x, t, y):
    train, test = train_test_split(np.arange(len(t)), test_size=0.4, random_state=7)
    pred = []
    for arm in (0, 1):
        idx = train[t[train] == arm]
        if len(np.unique(y[idx])) != 2:
            raise ValueError("Each training arm needs both outcomes")
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=9, max_iter=75, min_samples_leaf=90, random_state=19
        )
        pred.append(model.fit(x[idx], y[idx]).predict_proba(x[test])[:, 1])
    budget = len(test) // 5
    scores = {
        "Random": np.random.default_rng(41).random(len(test)),
        "Response": pred[1],
        "Uplift": pred[1] - pred[0],
    }
    masks = {name: pick(score, budget) for name, score in scores.items()}
    z = pseudo_outcome(t[test], y[test], t[train].mean())
    totals = {name: interval(mask * z) for name, mask in masks.items()}
    totals["Uplift minus response"] = interval(
        (masks["Uplift"].astype(int) - masks["Response"]) * z
    )
    return len(test), budget, totals, scores, z


def compare(x, t, y):
    return estimate(x, t, y)[:3]


def gains(scores, z, draws=500):
    """IPW gains per eligible person. Integrate over the targeted fraction."""
    n = len(z)
    order = np.argsort(-np.column_stack(list(scores.values())), axis=0, kind="stable")
    paths = np.vstack([np.zeros(order.shape[1]), np.cumsum(z[order], axis=0) / n])
    frac = np.arange(n + 1) / n
    centered = paths - frac[:, None] * paths[-1]
    # Midpoint rank identity for the trapezoidal area of each empirical step path.
    area = np.trapz(paths, x=frac, axis=0)
    qini = area - paths[-1] / 2
    rng = np.random.default_rng(216)
    a = np.empty((draws, len(scores)))
    q = np.empty_like(a)
    for b in range(draws):
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        for j, idx in enumerate(order.T):
            reps = count[idx]
            midpoint = (np.cumsum(reps) - 0.5 * reps) / n
            weights = z[idx] * reps / n
            a[b, j] = np.sum(weights * (1 - midpoint))
            q[b, j] = a[b, j] - 0.5 * weights.sum()
    return (
        frac,
        centered,
        area,
        qini,
        np.quantile(a, [0.025, 0.975], axis=0),
        np.quantile(q, [0.025, 0.975], axis=0),
    )


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--criteo")
    path = parser.parse_args().criteo
    if path:
        x, t, y, visits = load(path, True)
    else:
        x, t, y = trial()
    out = Path("reports")
    out.mkdir(exist_ok=True)
    label = "Criteo v2.1 sample" if path else "Synthetic data"
    lines = [
        f"# {label}",
        "",
        f"Sample of {len(y):,} people with {y[t == 0].sum():,} control and {y[t == 1].sum():,} treatment conversions.",
        "",
    ]
    outcomes = [("Conversions (primary)", y)]
    if path:
        outcomes.append(("Visits (secondary)", visits))
    fig, axes = plt.subplots(
        len(outcomes), 2, figsize=(10, 3.35 * len(outcomes) + 0.5), squeeze=False
    )
    for i, (title, target) in enumerate(outcomes):
        n, budget, rows, scores, z = estimate(x, t, target)
        lines += [
            f"## {title}",
            "",
            f"Holdout of {n:,} people. Each list gets {budget:,} contacts.",
            "",
            "| Policy | Estimated extra outcomes | Approximate 95% interval |",
            "| --- | ---: | ---: |",
        ]
        for name, (mid, low, high) in rows.items():
            lines.append(f"| {name} | {mid:,.0f} | {low:,.0f} to {high:,.0f} |")
        decision = (
            "Propose an online test."
            if rows["Uplift minus response"][1] > 0
            else "Keep response targeting at this budget."
        )
        lines += [
            "",
            decision
            if i == 0
            else "This secondary outcome cannot override the conversion decision.",
            "",
            "| Rule | AUUC per 1,000 [95% interval] | Qini area per 1,000 [95% interval] |",
            "| --- | ---: | ---: |",
        ]
        xfrac, curves, area, qini, aci, qci = gains(scores, z)
        left, right = axes[i]
        for j, (name, color) in enumerate(
            zip(scores, ["#788490", "#215585", "#058771"])
        ):

            def cell(value, bounds):
                return f"{1000 * value:.3f} [{bounds[0] * 1000:.3f}, {bounds[1] * 1000:.3f}]"

            lines.append(
                f"| {name} | {cell(area[j], aci[:, j])} | {cell(qini[j], qci[:, j])} |"
            )
            mid, low, high = rows[name]
            left.errorbar(mid, name, xerr=high - mid, fmt="o", capsize=5, color=color)
            right.plot(
                xfrac * 100, curves[:, j] * 1000, color=color, label=name, lw=1.3
            )
        lines.append("")
        left.set_title(title)
        left.margins(y=0.35)
        left.set_xlabel("Estimated additional outcomes at 20%")
        left.axvline(0, color="gray", lw=0.7)
        right.set_title("Qini curve above proportional targeting")
        right.axvline(20, ls="--", lw=0.8, color="gray")
        right.axhline(0, lw=0.7, color="gray")
        right.set(xlabel="Contacted (%)", ylabel="Gain per 1,000")
        right.legend(fontsize=8)
    lines += [
        "![Budget comparison and gains](chart.png)",
        "",
        "The fixed-budget comparison uses paired holdout contributions. AUUC integrates cumulative inverse-weighted gain over the fraction contacted. Qini area subtracts the straight line from zero to total gain. Random uses a fixed random ordering.",
        "",
        "Area intervals use 500 holdout row bootstraps. The estimator treats the fitted rankings and assignment probability as fixed. The intervals exclude model training variation.",
    ]
    fig.suptitle(label + " | Equal-budget targeting", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "chart.png", dpi=130)
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

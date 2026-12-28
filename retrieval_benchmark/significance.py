"""
significance.py
---------------
Are the differences between configurations bigger than query-sampling noise?

With 19 scored queries, one query moves Recall@5 by about 0.05, so a table of
means on its own cannot say which configuration is better. This script reads
results/results.json and, for each pair of configurations, resamples the
queries with replacement (paired bootstrap: both configurations are scored on
the same resampled queries) to get a 95% interval for the difference.

If the interval contains 0, the data do not separate the two configurations.

Usage:
    python significance.py
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

RESULTS_PATH = Path("results/results.json")
N_RESAMPLES = 10_000
SEED = 42


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = N_RESAMPLES, seed: int = SEED):
    """Mean difference a - b with a 95% interval, resampling queries."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = (a[idx] - b[idx]).mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float((a - b).mean()), float(low), float(high)


def load_scores(path: Path = RESULTS_PATH) -> dict:
    """{config: {metric: array over scored queries, in the same query order}}."""
    results = json.loads(path.read_text(encoding="utf-8"))
    skipped = set(results.get("unanswerable", []))
    scores = {}
    for cfg in results["config_results"]:
        rows = [r for r in cfg["per_query"] if r["qid"] not in skipped]
        scores[cfg["config"]] = {
            "qids": [r["qid"] for r in rows],
            "recall": np.array([r["recall"] for r in rows]),
            "mrr": np.array([r["mrr"] for r in rows]),
        }
    return scores


def main():
    scores = load_scores()
    names = list(scores)
    n = len(scores[names[0]]["qids"])
    assert all(scores[c]["qids"] == scores[names[0]]["qids"] for c in names), "query order differs"

    print(f"Paired bootstrap over {n} queries, {N_RESAMPLES:,} resamples, 95% intervals\n")
    print(f"{'Comparison':<22}{'Metric':<10}{'Diff':>8}   {'95% interval':<20}Verdict")
    print("-" * 78)
    for a, b in combinations(names, 2):
        for metric, label in (("recall", "Recall@5"), ("mrr", "MRR@5")):
            diff, low, high = paired_bootstrap(scores[a][metric], scores[b][metric])
            verdict = "separated" if low > 0 or high < 0 else "not separated"
            print(f"{a + ' - ' + b:<22}{label:<10}{diff:>+8.3f}   [{low:+.3f}, {high:+.3f}]    {verdict}")


if __name__ == "__main__":
    main()

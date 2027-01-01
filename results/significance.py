"""Compare two systems query by query: a paired bootstrap from the files in per-query/.

  python3 results/significance.py C:BGE-base A:BM25

Prints the difference of the means (first minus second) with its 95% interval. An interval that does not contain 0 means
that the difference is larger than chance over the choice of queries can explain. For the mean over BEIR every test set
counts the same, whatever its number of queries. It needs only NumPy."""
import collections
import gzip
import sys
from pathlib import Path

import numpy as np

SHOW = {"msmarco": ("mrr10", "recall100", "recall1000"), "dl19": ("ndcg10", "recall1000"), "dl20": ("ndcg10", "recall1000")}
SAMPLES = 4000


def load(system):
    """{test set: {query: {metric: score}}}, in the order of the file."""
    tests = collections.defaultdict(dict)
    with gzip.open(Path(__file__).parent / f"per-query/{system}.tsv.gz", "rt", encoding="utf8") as f:
        names = f.readline().rstrip("\n").split("\t")[2:7]
        for line in f:
            test, query, *values = line.rstrip("\n").split("\t")
            tests[test][query] = dict(zip(names, map(float, values[:len(names)])))
    return tests


def resample(d, rng):
    """The mean of SAMPLES random draws of the queries, with replacement."""
    out = np.empty(SAMPLES)
    for i in range(0, SAMPLES, 200):
        out[i:i + 200] = d[rng.integers(0, len(d), (200, len(d)))].mean(1)
    return out


def compare(first, second, rng):
    """Rows of (test set, metric, difference, lower end, upper end)."""
    a, b = load(first), load(second)

    def difference(test, metric):
        assert a[test].keys() == b[test].keys(), f"{first} and {second} did not answer the same queries in {test}"
        return np.array([a[test][q][metric] - b[test][q][metric] for q in a[test]])

    beir = sorted(t for t in a if t.startswith("beir-") and t in b)
    wanted = [(t, m, [t]) for t, metrics in SHOW.items() for m in metrics]
    wanted += [("mean of BEIR", m, beir) for m in ("ndcg10", "recall100")] + [(t, "ndcg10", [t]) for t in beir]
    for name, metric, tests in wanted:
        d = [difference(t, metric) for t in tests]
        low, high = np.percentile(np.mean([resample(x, rng) for x in d], axis=0), [2.5, 97.5])
        yield name, metric, float(np.mean([x.mean() for x in d])), float(low), float(high)


if __name__ == "__main__":
    if len(sys.argv) < 2 or any(p.count(":") != 1 for p in sys.argv[1:]):
        sys.exit(__doc__)
    rng = np.random.default_rng(0)
    for pair in sys.argv[1:]:
        first, second = pair.split(":")
        print(f"{first} minus {second}")
        for name, metric, mean, low, high in compare(first, second, rng):
            print(f"  {name:22s} {metric:10s} {mean:+.3f}  [{low:+.3f}, {high:+.3f}]  {'' if low > 0 or high < 0 else 'could be chance'}")

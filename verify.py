#!/usr/bin/env python3
"""Offline score check. Run with Python 3.10+ from any directory. Standard library only."""
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parent / "results"
SYSTEMS = ("A", "B", "C", "D", "BM25", "BM25-tuned", "BM25-RM3", "ANCE", "BGE-base",
           "BERT-base", "BERT-large")
METRICS = ("mrr10", "ndcg10", "recall100", "recall1000", "success5")
WEIGHTS = tuple(1 / math.log2(i + 2) for i in range(10))
BEIR = {"beir-" + name for name in (
    "arguana", "climate-fever", "dbpedia-entity", "fever", "fiqa", "hotpotqa", "nfcorpus",
    "nq", "quora", "scidocs", "scifact", "trec-covid", "webis-touche2020")}
TESTS = BEIR | {"msmarco", "dl19", "dl20"}
MACRO = "beir13-mean"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def match(actual, expected, label):
    if not math.isclose(actual, float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"{label}: calculated {actual}, recorded {expected}")


def read(name):
    with (RESULTS / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def numbers(field):
    return list(map(int, field.split(","))) if field else []


def dcg(grades):
    return sum(g * w for g, w in zip(grades, WEIGHTS))


def score(row, where):
    """Derive binary measures from hit positions, and graded nDCG from the top ten gains."""
    n = int(row["relevant"])
    hits = numbers(row["hit_ranks"])
    gains, ideal = numbers(row["gains10"]), numbers(row["ideal10"])
    level = 2 if row["test"] in {"dl19", "dl20"} else 1
    require(0 <= len(hits) <= n and hits == sorted(set(hits)) and
            (not hits or 1 <= hits[0] <= hits[-1] <= 1000), where + " invalid hit ranks")
    require(len(gains) <= 10 and len(ideal) <= 10 and all(x >= 0 for x in gains)
            and all(x > 0 for x in ideal) and sorted(ideal, reverse=True) == ideal,
            where + " invalid graded gains")
    require([i for i, g in enumerate(gains, 1) if g >= level] == [i for i in hits if i <= 10],
            where + " rank/grade mismatch")
    require(sum(g >= level for g in ideal) == min(10, n), where + " invalid relevance count")
    first = hits[0] if hits else 0
    require(first == int(row["first_relevant_rank"]), where + " wrong first rank")
    best = dcg(ideal)
    values = (1 / first if 0 < first <= 10 else 0, dcg(gains) / best if best else 0,
              sum(i <= 100 for i in hits) / max(1, n), len(hits) / max(1, n), int(0 < first <= 5))
    for metric, value in zip(METRICS, values):
        require(0 <= value <= 1 + 1e-12, where + " score outside [0, 1]")
        match(value, row[metric], where + " " + metric)
    return values


def means(rows):
    return tuple(fmean(column) for column in zip(*rows))


def verify_system(name, summary, shared, marco):
    data = {t: [] for t in TESTS}
    unique, repeated = [], []
    check = json.loads((RESULTS / "checks" / (name + ".json")).read_text(encoding="utf8"))
    with gzip.open(RESULTS / "per-query" / (name + ".tsv.gz"), "rt", encoding="utf8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            t, q = r["test"], int(r["query"])
            at = f"{name}/{t}/{q}"
            require(t in TESTS and q == len(data[t]) + 1, at + " missing or duplicate row")
            key = t, q
            info = r["ideal10"], r["relevant"], r["in_train"]
            require(shared.setdefault(key, info) == info, at + " mismatch across systems")
            require(r["in_train"] in (("0", "1") if t == "msmarco" else ("0",)), at + " overlap flag")
            row = score(r, at)
            data[t].append(row)
            if t == "msmarco":
                (repeated if r["in_train"] == "1" else unique).append(row)
                marco.setdefault(q, {})[name] = int(r["first_relevant_rank"])
    require(len(unique) == 6929 and len(repeated) == 51, name + " MS MARCO overlap")
    require(sum(map(len, data.values())) == 40311, name + " row count")
    totals = {t: means(rows) for t, rows in data.items()}
    totals[MACRO] = means(totals[t] for t in sorted(BEIR))
    for t, scores in totals.items():
        saved = summary[name, t]
        reference = check[t if t != MACRO else "beir13 mean"]
        count = len(data[t]) if t != MACRO else len(BEIR)
        require(count == int(saved["queries"]) == reference.get("n", 13), name + "/" + t + " count")
        for metric, value in zip(METRICS, scores):
            label = f"{name}/{t} {metric}"
            match(value, saved[metric], label)
            match(value, reference[metric]["kit"], label + " evaluator")
            match(value, reference[metric]["trec_eval"], label + " trec_eval")
    overlap = check["msmarco without repeated queries"]
    for metric, clean, seen in zip(METRICS, means(unique), means(repeated)):
        match(clean, overlap[metric]["trec_eval"], name + " excluding overlap")
        match(seen, overlap[metric]["removed_ones"], name + " on overlap")
    return totals


def main():
    saved = read("scores.csv")
    summary = {(r["system"], r["test"]): r for r in saved}
    require(len(summary) == len(saved) == 187, "Expected 11 x (16 test sets + 1 macro average)")
    shared, marco, totals = {}, {}, {}
    print("              MS MARCO                            DL19     DL20     BEIR-13")
    print("System        MRR@10   nDCG@10  R@100    R@1000   nDCG@10  nDCG@10  nDCG@10  R@100")
    for name in SYSTEMS:
        t = totals[name] = verify_system(name, summary, shared, marco)
        values = (*t["msmarco"][:4], t["dl19"][1], t["dl20"][1], *t[MACRO][1:3])
        print(f"{name:12}  " + " ".join(f"{x:.6f}" for x in values))
    pairs = read("paired.csv")
    distinct = set()
    for r in pairs:
        a, b, t, m = (r[k] for k in ("system", "reference", "test", "metric"))
        j = METRICS.index(m)
        delta = totals[a][t][j] - totals[b][t][j]
        match(delta, r["difference"], f"{a} - {b} {t} {m}")
        distinct.add((frozenset((a, b)), t, m))
    require(len(distinct) == len(pairs) == 55 * 22, "Incomplete paired scores")
    print(f"\nVerified {len(shared):,} queries per system, 176 test runs and 11 BEIR macro averages.")
    print("Five metrics per run match the saved evaluator and trec_eval scores.")
    print("All 1,210 paired differences match. Bootstrap intervals are supplied separately.")
    print("MS MARCO first-place counts:", ", ".join(
        f"{s} {sum(q[s] == 1 for q in marco.values())}" for s in SYSTEMS))


if __name__ == "__main__":
    main()

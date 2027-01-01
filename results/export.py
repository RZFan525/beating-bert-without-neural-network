"""Extract the numeric evidence needed to rescore a set of completed runs.

From the repository root, e.g. python3 results/export.py --out work/export C D
All systems in one invocation share the same anonymous row keys. Reruns shuffle
the keys. The original text, ids, and mappings stay out of the output.
"""
import argparse
import csv
import gzip
import json
import random
import re
from contextlib import ExitStack
from pathlib import Path

METRICS = ("mrr10", "ndcg10", "recall100", "recall1000", "success5")


def records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def repeated(data):
    train = {normalize(q["text"]) for part in ("fit", "dev")
             for q in records(data / "public" / part / "queries.jsonl")}
    return {q["id"] for q in records(data / "private/tests/msmarco/queries.jsonl")
            if normalize(q["text"]) in train}


def read_labels(test):
    labels = {}
    with (test / "qrels.tsv").open(encoding="utf8") as src:
        for q, d, v in csv.reader(src, delimiter="\t"):
            labels.setdefault(q, {})[d] = int(v)
    return labels


def series(values):
    return ",".join(map(str, values))


def extract(folder, labels, level, repeated_queries):
    per = records(folder / "per_query.jsonl")
    runs = records(folder / "ranking.jsonl.gz")
    rows = {}
    for stats, ranking in zip(per, runs, strict=True):
        q = ranking["qid"]
        ids = ranking["ids"]
        if q in rows or stats["qid"] != q or not len(ids) == len(set(ids)) <= 1000:
            raise ValueError(f"Inconsistent ranking in {folder}")
        rel = labels[q]
        hits = [i for i, doc in enumerate(ids, 1) if rel.get(doc, 0) >= level]
        actual = [max(0, rel.get(doc, 0)) for doc in ids[:10]]
        ideal = sorted((v for v in rel.values() if v > 0), reverse=True)[:10]
        rows[q] = [*(stats[m] for m in METRICS), stats["first"], stats["relevant"],
                   series(hits), series(actual), series(ideal), int(q in repeated_queries)]
    if rows.keys() != labels.keys():
        raise ValueError(f"Incomplete query coverage in {folder}")
    return rows


def export(args):
    data = args.data or args.runs / "data"
    systems = {}
    for entry in args.systems:
        name, _, directory = entry.partition("=")
        if not re.fullmatch("[a-zA-Z0-9_-]+", name) or name in systems:
            raise ValueError(f"Expected a unique system name, got {name}")
        systems[name] = args.runs / (directory or name) / "results"
    tests = sorted(f.parent.name for f in next(iter(systems.values())).glob("*/ranking.jsonl.gz"))
    if not tests or any(sorted(f.parent.name for f in folder.glob("*/ranking.jsonl.gz")) != tests
                        for folder in systems.values()):
        raise ValueError("All systems must have rankings for the same tests")
    overlap = repeated(data) if "msmarco" in tests else set()
    args.out.mkdir(exist_ok=False, parents=True)
    with ExitStack() as stack:
        writers = {}
        for name in systems:
            stream = stack.enter_context(gzip.open(args.out / (name + ".tsv.gz"), "xt",
                                                  encoding="utf8", newline="", compresslevel=6))
            w = writers[name] = csv.writer(stream, delimiter="\t", lineterminator="\n")
            w.writerow(["test", "query", *METRICS, "first_relevant_rank", "relevant", "hit_ranks",
                        "gains10", "ideal10", "in_train"])
        for t in tests:
            split = data / "private/tests" / t
            level = json.loads((split / "manifest.json").read_text())["threshold"]
            labels = read_labels(split)
            order = list(labels)
            random.SystemRandom().shuffle(order)
            for name, folder in systems.items():
                rows = extract(folder / t, labels, level, overlap if t == "msmarco" else set())
                writers[name].writerows([t, i, *rows[q]] for i, q in enumerate(order, 1))
            print(f"{t}: {len(order)} queries x {len(systems)} systems", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("work"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new directory")
    parser.add_argument("systems", nargs="+", help="one or more NAME or NAME=FOLDER arguments")
    export(parser.parse_args())

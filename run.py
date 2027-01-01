#!/usr/bin/env python3
"""Run any of the search programs in this repository.

  python3 run.py check                                  every program is still byte for byte what was sealed
  python3 run.py data --sets train                      download MS MARCO: 8.8 million passages, 502,939 labeled queries
  python3 run.py fit A                                  learn from those labels (hours; see the README for time and memory)
  python3 run.py build A my-docs.jsonl my-index         index your own documents, one {"id": "...", "text": "..."} per line
  python3 run.py search A my-index "how long does ups ground usually take" --texts my-docs.jsonl
  python3 run.py test A --sets ms beir13                the official test: MS MARCO dev, TREC DL 2019 and 2020, BEIR

A, B, C and D are the four programs. BM25, BM25-tuned, BM25-RM3, BERT-base, BERT-large, ANCE and
BGE-base work the same way.
Needs Linux on x86-64 with AVX2, g++, Python 3.11 or newer, NumPy and SciPy. Everything it makes goes to work/."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIT = HERE / "experiment/kit"
sys.dont_write_bytecode = True
sys.path[:0] = [str(KIT / "agent/tools"), str(KIT / "host")]
import core                                                                    # the evaluator that every number here comes from
from suites import SUITES, expand

os.environ.setdefault("NNR_BASELINES", str(HERE / "baselines"))                # where the neural ones look for their weights


def source(name):
    for p in (HERE / "programs" / name / "program", HERE / "baselines" / name / "program"):
        if (p / "retriever.py").is_file():
            return p
    known = sorted(p.parent.parent.name for d in ("programs", "baselines") for p in (HERE / d).glob("*/program/retriever.py"))
    sys.exit(f"There is no program {name}. Choose one of: {', '.join(known)}")


def fitted(a):
    model = a.model or a.work / a.name / "model"
    if not model.is_dir():
        sys.exit(f"No fitted model at {model}. Make one with: python3 run.py fit {a.name}")
    return model


def finish(attempt, target):
    """Results appear under their name only when they are complete."""
    target.parent.mkdir(parents=True, exist_ok=True)
    attempt.rename(target)


def attempt(target):
    return target.with_name(f"{target.name}.unfinished-{time.time_ns()}")


# ---------------------------------------------------------------- commands
def check(a):
    """Verify the four sources and the corresponding experimental inputs against their seals."""
    kit = {"task.md": KIT / "agent/task.md", "api.md": KIT / "agent/api.md"}
    for s, prompt in zip("ABCD", ("seed", "seed", "extended", "revised")):
        folder = HERE / "programs" / s
        seal, conf = core.read(folder / "seal.json"), core.read(folder / "resources.json")
        core.require(conf["prompt"] == prompt and conf["public_hash"] == seal["data"],
                     f"{s}: unexpected prompt or training split")
        initial = None if prompt == "seed" else core.tree(KIT / "agent/baseline")
        core.require(conf["start"] == initial, f"{s}: starting code differs")
        given = {**kit, "resources.json": folder / "resources.json",
                 "prompt.md": KIT / f"prompts/{prompt}.md",
                 "explore-policy/SKILL.md": KIT / "agent" / ("" if prompt == "revised" else "original") / "explore-policy/SKILL.md"}
        given |= {f"tools/{p.name}": p for p in (KIT / "agent/tools").glob("*.py")}
        core.require({f for f in seal["files"] if f.startswith("tools/")} ==
                     {f for f in given if f.startswith("tools/")}, f"{s}: tool list differs")
        wrong = [f for f, p in given.items() if core.sha(p) != seal["files"][f]]
        core.require(core.tree(folder / "program") == seal["source"], f"The source of {s} has changed")
        core.require(not wrong, f"{s}: changed since the seal: {wrong}")
        start = "BM25" if initial else "empty"
        print(f"{s}: {len(seal['source'])} source files, {prompt} prompt, {start} start, config and tools verified")


def data(a):
    subprocess.run([sys.executable, "-B", str(KIT / "host/download.py"), "--root", str(a.data), "--sets", *a.sets], check=True)


def fit(a):
    """The program learns from all labeled training queries, with seed 0, as before the official test."""
    code, target, public = source(a.name), a.model or a.work / a.name / "model", a.data / "public"
    core.require(not target.exists(), f"{target} exists already")
    core.require((public / "manifest.json").is_file(), "Download the training data first: python3 run.py data --sets train")
    core.verify_data(public)
    new = attempt(target)
    with tempfile.TemporaryDirectory(prefix="train-", dir=a.data) as t:
        for f in ("queries.jsonl", "qrels.tsv"):
            (Path(t) / f).write_bytes(b"".join((public / part / f).read_bytes() for part in ("fit", "dev")))
        done = core.prepare(code, "fit", [public / "corpus.jsonl", Path(t)], new)
    finish(new, target)
    print(f"{target}: {done['bytes'] / 1e9:.2f} GB in {done['seconds'] / 3600:.2f} h")


def build(a):
    code, model = source(a.name), fitted(a)
    core.require(not a.index.exists(), f"{a.index} exists already")
    seen, new = set(), attempt(a.index)
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf8") as t:
        with a.corpus.open(encoding="utf8") as f:
            for n, line in enumerate(f, 1):
                d = json.loads(line)
                core.require(isinstance(d.get("id"), str) and d["id"] and d["id"] not in seen, f"line {n}: every document needs an id of its own, as text")
                seen.add(d["id"])
                t.write(json.dumps({"id": d["id"], "title": d.get("title") or "", "text": d.get("text") or ""}, ensure_ascii=False) + "\n")
        t.flush()
        done = core.prepare(code, "build", [Path(t.name), model], new)
    finish(new, a.index)
    print(f"{a.index}: {len(seen):,} documents, {done['bytes'] / 1e9:.2f} GB in {done['seconds']:.0f} s")


def search(a):
    code, model = source(a.name), fitted(a)
    lines = "".join(json.dumps([q, a.k], ensure_ascii=False) + "\n" for q in a.queries).encode()
    with tempfile.TemporaryFile() as i, tempfile.TemporaryFile() as o:
        i.write(lines)
        i.seek(0)
        core.execute(code, "search", [model, a.index], stdin=i, stdout=o)
        o.seek(0)
        found = [json.loads(x) for x in o]
    want, text = {d for ids, _ in found for d in ids}, {}
    if a.texts:
        with a.texts.open(encoding="utf8") as f:
            text = {d["id"]: f"{d.get('title') or ''} {d.get('text') or ''}".strip() for d in map(json.loads, f) if d["id"] in want}
    for q, (ids, ns) in zip(a.queries, found):
        print(f"\n{q}   ({ns / 1e6:.0f} ms)")
        for rank, d in enumerate(ids, 1):
            print(f"{rank:4d}  {d}  {text.get(d, '')[:150]}")


def test(a):
    """One index per collection, every query against the whole collection, scores as in trec_eval. Finished parts are kept."""
    code, model, out = source(a.name), fitted(a), a.work / a.name
    tests = a.sets if a.sets == ["toy"] else expand(a.sets)                    # toy: twelve sentences, to see that everything works
    for name in tests:
        core.require((a.data / "private/tests" / name / "manifest.json").is_file(), f"Download it first: python3 run.py data --sets {name}")
    results = {}
    for name in tests:
        target, split = out / "results" / name, a.data / "private/tests" / name
        if not (target / "metrics.json").is_file():
            meta = core.verify_data(split)
            home = a.data / "public" if meta["corpus"] == "ms" else a.data / "private/corpora" / meta["corpus"]
            index = out / "indexes" / meta["corpus"]
            if not index.exists():
                core.verify_data(home)
                new = attempt(index)
                done = core.prepare(code, "build", [home / "corpus.jsonl", model], new)
                finish(new, index)
                print(f"{meta['corpus']}: index of {done['bytes'] / 1e9:.2f} GB in {done['seconds']:.0f} s", flush=True)
            meta["docs"] = core.read(home / "manifest.json")["docs"]
            new = attempt(target)
            scores = core.evaluate(code, model, index, home / "corpus.jsonl", split, new, meta=meta)
            core.save(new / "metrics.json", scores)
            finish(new, target)
        results[name] = core.read(target / "metrics.json")
        print(f"{name:24s}", "  ".join(f"{k} {results[name][k]:.4f}" for k in core.METRICS), f" p95 {results[name]['p95_ms']:.0f} ms", flush=True)
    if set(SUITES["beir13"]) <= set(results):
        print(f"{'mean of the 13 of BEIR':24s}", "  ".join(f"{k} {sum(results[t][k] for t in SUITES['beir13']) / 13:.4f}" for k in core.METRICS))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="what", required=True, metavar="check | data | fit | build | search | test")
    place = argparse.ArgumentParser(add_help=False)
    place.add_argument("--work", type=Path, default=Path("work"), help="folder for models, indexes and results (default: work)")
    place.add_argument("--data", type=Path, help="folder of the downloaded collections (default: WORK/data)")
    one = argparse.ArgumentParser(add_help=False)
    one.add_argument("name", help="A, B, C, D, BM25, BM25-tuned, BM25-RM3, BERT-base, BERT-large, ANCE or BGE-base")
    one.add_argument("--model", type=Path, help="fitted model (default: WORK/NAME/model)")
    for what, run, parents in (("check", check, []), ("data", data, [place]), ("fit", fit, [one, place]), ("build", build, [one, place]), ("search", search, [one, place]), ("test", test, [one, place])):
        s = sub.add_parser(what, parents=parents)
        s.set_defaults(run=run)
        if what == "data":
            s.add_argument("--sets", nargs="+", default=["train"], help="train, ms, beir13 or single tests such as beir-scifact")
        if what == "build":
            s.add_argument("corpus", type=Path)
        if what in ("build", "search"):
            s.add_argument("index", type=Path)
        if what == "search":
            s.add_argument("queries", nargs="+")
            s.add_argument("-k", type=int, default=10, help="how many results")
            s.add_argument("--texts", type=Path, help="the corpus, to print the passages")
        if what == "test":
            s.add_argument("--sets", nargs="+", default=["ms", "beir13"], help="ms, beir13 or single tests such as beir-scifact")
    a = p.parse_args()
    for k in ("work", "data", "model", "index", "corpus", "texts"):
        if getattr(a, k, None):
            setattr(a, k, getattr(a, k).resolve())
    if "work" in a:
        a.data = a.data or a.work / "data"
        a.data.mkdir(parents=True, exist_ok=True)
    try:
        a.run(a)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"{e}")
    except subprocess.CalledProcessError as e:
        sys.exit(f"The program stopped with an error (exit code {e.returncode}); its own message is above")


if __name__ == "__main__":
    main()

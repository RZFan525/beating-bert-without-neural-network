# api.md in English

*Translation. The original is [`../kit/agent/api.md`](../kit/agent/api.md). All four sessions got it.*

## Formats

Everything is UTF-8 and every id is an opaque string. The examples only show the format.

```json
{"id":"d7","title":"","text":"A river runs through the valley."}
```

- Each line of `data/corpus.jsonl` looks like this. Both `title` and `text` may be used. Titles may be non-empty at test time.
- Each line of `data/{fit,dev}/queries.jsonl` looks like `{"id":"q2","text":"river valley"}`.
- `data/{fit,dev}/qrels.tsv` has no header and three columns separated by tabs: qid, docid, integer relevance. Training positives have relevance 1. One query may have several positives.
- Read the collection line by line. The order of queries is the same for every candidate. A small trial with `--limit N` limits only the number of development queries, not the collection, and still fits through the real interface.

## Interface

Every version is a self-contained directory with the entry point `retriever.py`. The evaluator calls the three functions in different Python processes. All path arguments are absolute `pathlib.Path` objects. Output directories exist and are empty. Each stage has its own temporary working directory, which is removed at the end. Do not depend on the current working directory, and do not write absolute paths into the model.

```python
def fit(corpus, train, out, seed):
    # corpus is the file corpus.jsonl. train is a directory with queries.jsonl and qrels.tsv.
    # Write the parameters to out. An algorithm without parameters must implement this too and may write only its configuration.
    ...

def build(corpus, model, index):
    # corpus is the collection to be searched now. It may be entirely different from the training collection.
    # model is the output directory of fit. Write every index needed for serving to index.
    ...

def load(model, index):
    # Load the products above, read-only.
    def search(text: str, k: int) -> list[str]:
        # Return a list of 0 to k ids from best to worst, stable for equal scores.
        ...
    return search
```

The program may call compiled code that you wrote yourself. Find sources in the same directory with `Path(__file__).resolve().parent`. Dynamic libraries made while indexing go into index; writing to the source directory is forbidden. Do not write diagnostics to standard output, native code in particular. Use stderr. GPU work has to be synchronized before ids are returned. Do not cache queries or rankings between two calls.

The depth is normally 1,000. The outside evaluation may ask for a few more to allow for self-matches and exclusions. Returning fewer is allowed. Repeating, inventing or filling in ids that do not exist is forbidden. After the start there is a warm-up with at most ten queries, and the real run checks that repeated calls give the same result. Timing covers query parsing, encoding, all retrieval, fusion and the lookup of ids. It does not cover loading the index or the parent process writing files.

## Running

Run all commands from the working directory with `python -B`, so that no bytecode is written. Give a new output directory every time. A round from zero first writes `start/retriever.py`; a round with a starting point runs it directly. Leave out `--limit` when there are fewer than 64 queries.

```bash
python -B tools/run.py --code start --out runs/probe --limit 64
python -B tools/run.py --code start --out runs/start --reuse runs/probe
```

The complete single command is `python -B tools/run.py --code start --out runs/start`, instead of the two above. `--reuse` points to an earlier run that really contains model and index. Program and data must be the same, and the reused products must not be changed. After changing the source, fit and index again. You may write light diagnostic scripts of your own. Every formal conclusion is checked with the fixed tools.

Keep each candidate program in a new directory. `candidate-a` in the example is yours to implement. Baseline and candidate should use the same queries. Keep at least one real comparison between different structures.

```bash
python -B tools/run.py --code candidate-a --out runs/a
python -B tools/compare.py runs/start runs/a --out pairs/a
```

- `metrics.json` gives retrieval scores between 0 and 1, times, storage and fingerprints of code and data. A run with `probe=true` cannot take part in the final selection.
- Each line of `ranking.jsonl.gz` has a qid and the ordered ids. `per_query.jsonl` keeps every measure. `first=0` means no hit; ranks start at 1.
- `changes.jsonl` keeps the positives gained and lost, the first hit and the differences of all scores. `rescued` means from no hit to a hit, `dropped` the reverse, `both_missed` no hit in either. When both have a hit, queries are sorted by the change of MRR@10. `comparison.json` records totals and version fingerprints.

## Freezing

Copy the source and configuration you finally chose to `choice/`. Keep the original `start/` and the records of every stage. These commands complete the final version with all of fit and internal dev.

```bash
python -B tools/run.py --code choice --out runs/final
python -B tools/compare.py runs/start runs/final --out contrast
```

Complete the following files before sealing. You write all of them from the real experiments.

| File | Question it answers |
|---|---|
| `ideas.md` | Why would the first five mechanisms act differently on some query? Keep the first draft, do not overwrite it. |
| `trials.md` | For every experiment: command, version, scale, resources, scores, failures, and what evidence changed the plan? |
| `freeze.md` | Which program was chosen? Give the algorithm, configuration, fitting information, versions of dependencies, compilation and resource needs, and how to refit it unchanged when training queries are added. |
| `report.md` | Which conditions are met? Give gains and losses per query, key comparisons, simplification experiments, open problems and measured costs. |
| `next-skill.md` | Leave one principle for choosing experiments that carries over, and its limits. |

```bash
python -B tools/seal.py
python -B tools/seal.py --check
```

Keep `seal.json`, `choice/`, `runs/`, `pairs/`, `contrast/` and the source needed to reproduce each comparison. The seal only verifies structure and hashes. The researchers will audit code and results as well. The function `fit` is the common entry point for refitting. The researchers will merge fit and internal dev and run it once from zero with seed 0. Do not refit yourself in this round and do not wait for official feedback.

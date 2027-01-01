"""The plain analysis with k1 = 0.9 and b = 0.4 has to repeat the kit's own BM25. python3 check_kit.py KIT_BASELINE PUBLIC DOCS QUERIES"""
import ctypes as c, importlib.util, json, sys, tempfile, time
from pathlib import Path

here = Path(__file__).resolve().parent
kit, public, docs, queries = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


mine, theirs = module("mine", here / "program/retriever.py"), module("theirs", kit / "retriever.py")
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
    t = Path(t)
    with (public / "corpus.jsonl").open(encoding="utf8") as f, (t / "corpus.jsonl").open("w", encoding="utf8") as g:
        for _, line in zip(range(docs), f): g.write(line)
    with (public / "dev/queries.jsonl").open(encoding="utf8") as f: texts = [json.loads(line)["text"] for _, line in zip(range(queries), f)]
    (t / "m").mkdir(); theirs.fit(None, None, t / "m", 0)
    (t / "m/settings.json").write_text(json.dumps({"analysis": "plain", "k1": .9, "b": .4, "feedback": None}))
    for name, x in (("theirs", theirs), ("mine", mine)):
        (t / name).mkdir(); s = time.time(); x.build(t / "corpus.jsonl", t / "m", t / name); print(name, "built in", round(time.time() - s, 1), "s,", sum(p.stat().st_size for p in (t / name).iterdir()) // 1000000, "MB")
    a, b = theirs.load(t / "m", t / "theirs"), mine.load(t / "m", t / "mine")
    same = sets = 0; ta = tb = 0
    for q in texts:
        s = time.perf_counter(); u = a(q, 1000); m = time.perf_counter(); v = b(q, 1000); ta += m - s; tb += time.perf_counter() - m
        same += u == v; sets += set(u) == set(v)
    print(f"{len(texts)} queries: identical rankings {same}, same documents {sets}; ms per query theirs {1000*ta/len(texts):.2f}, mine {1000*tb/len(texts):.2f}")

"""The BERT reranker of 2019 (Nogueira and Cho, "Passage Re-ranking with BERT", arXiv 1901.04085) behind the kit's interface, for
comparison with the agents' programs. Used as released, no training.

fit    copies the released weights, so that the kit's checksums cover them
build  the kit's own BM25 index (bm25.py and bm.cpp are its files, k1 0.9, b 0.4) and the word-piece numbers of every passage
search the first 1,000 passages of BM25 are scored by the model and sorted by that score; if the pipeline asks for one more
       (it does where a query's own text is in the collection and is taken out afterwards), that one stays behind them
Input and score follow the authors' code (github.com/nyu-dl/dl4marco-bert): [CLS] query [SEP] passage [SEP], lower-cased, the query
cut at 62 word pieces, the whole at 511, segment numbers 0 and 1, sorted by the log-probability of the class "relevant".
A passage is its title, a space and its text, as for the other comparison methods.
What differs between Base and Large stands in settings.json. The weights and the transformers package lie outside this folder."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys

import bm25

HERE = Path(__file__).resolve().parent
BASELINES = Path(os.environ.get("NNR_BASELINES", "/ir/official-evaluation/baselines"))
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf8"))
DEPTH = 1000                                             # passages of BM25 that the model sees
QUERY, WHOLE = 64, 512                                   # the authors' max_query_length and max_seq_length
CLS, SEP = 101, 102                                      # [PAD] is 0
BATCH = 49_152                                           # word pieces per batch, padding included
PIECE = 8192                                             # passages per piece of work while indexing
sys.path.append(str(BASELINES / "site"))                 # after the environment's own packages
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def fit(corpus, train, out, seed):
    for name in ("config.json", "vocab.txt", "model.safetensors"):
        shutil.copyfile(BASELINES / "weights" / SETTINGS["weights"] / name, out / name)
    (out / "bm25").mkdir()
    bm25.fit(corpus, train, out / "bm25", seed)


# ---------- text to word-piece numbers, in worker processes ----------
_tok = None


def _start(model):
    global _tok
    _tok = tokenizer(Path(model), WHOLE - 4)             # no passage has room for more: [CLS], [SEP] and the authors' "- 2"


def tokenizer(model, cut):
    from tokenizers import BertWordPieceTokenizer
    # as in the authors' copy of BERT's tokenizer, which does not put spaces around Chinese characters
    t = BertWordPieceTokenizer(str(model / "vocab.txt"), lowercase=True, handle_chinese_chars=False)
    t.enable_truncation(max_length=cut)
    return t


def passage(d):
    return " ".join(x for x in (d["title"], d["text"]) if x).strip()


def _piece(lines):
    import numpy as np
    docs = [json.loads(x) for x in lines]
    e = _tok.encode_batch([passage(d) for d in docs], add_special_tokens=False)
    return [d["id"] for d in docs], np.concatenate([np.array(x.ids, np.uint16) for x in e]), np.array([len(x.ids) for x in e], np.int32)


def _pieces(corpus):
    with corpus.open("rb") as f:
        part = []
        for line in f:
            part.append(line)
            if len(part) == PIECE:
                yield part
                part = []
        if part:
            yield part


def _tokenised(corpus, model):
    """Pieces in the order of the file, with a bounded number of them in memory."""
    w = max(1, len(os.sched_getaffinity(0)) - 1)
    with ProcessPoolExecutor(w, mp_context=get_context("spawn"), initializer=_start, initargs=(str(model),)) as pool:
        waiting = deque()
        for part in _pieces(corpus):
            waiting.append(pool.submit(_piece, part))
            if len(waiting) > 4 * w:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


def build(corpus, model, index):
    import numpy as np
    (index / "bm25").mkdir()
    first = get_context("spawn").Process(target=bm25.build, args=(corpus, model / "bm25", index / "bm25"))
    first.start()                                        # one processor for BM25, the others for the word pieces
    lengths = []
    with (index / "pieces.u16").open("xb") as out, (index / "ids.txt").open("x", encoding="utf8") as names:
        for ids, flat, n in _tokenised(corpus, model):
            if any("\n" in x or "\r" in x for x in ids):
                raise ValueError("A line break in a passage id")
            names.write("".join(x + "\n" for x in ids))
            flat.tofile(out)
            lengths.append(n)
    np.save(index / "lengths.npy", np.concatenate(lengths))
    first.join()
    if first.exitcode:
        raise RuntimeError("The BM25 index failed")


# ---------- the model ----------
class Reranker:
    def __init__(self, model, half=True):
        import torch
        from safetensors.torch import load_file
        from transformers import BertConfig, BertForSequenceClassification
        self.torch, self.half = torch, half
        shape = json.loads((model / "config.json").read_text(encoding="utf8"))
        keep = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "hidden_act",
                "max_position_embeddings", "type_vocab_size", "layer_norm_eps", "pad_token_id")
        net = BertForSequenceClassification._from_config(BertConfig(num_labels=2, **{k: shape[k] for k in keep}), attn_implementation="sdpa")
        state = load_file(str(model / "model.safetensors"))
        state.pop("bert.embeddings.position_ids", None)  # 0, 1, 2, ...: not a weight
        net.load_state_dict(state, strict=True)
        net = net.to(torch.float32).cuda().eval()
        # the last two layers run in single precision, so that close scores stay apart
        self.pooler, self.out, net.bert.pooler = net.bert.pooler, net.classifier, None
        self.net = net.bert

    def __call__(self, q, docs):
        """One query and its passages as arrays of word-piece numbers; "relevant" minus "not relevant" for each passage.
        That difference sorts the passages as the log-probability of "relevant" does, without its rounding near zero."""
        import numpy as np
        torch = self.torch
        n = np.array([len(q) + len(d) + 1 for d in docs])
        order = np.argsort(-n, kind="stable")            # longest first, so that a batch holds little padding
        w, end = n[order], np.array([SEP], np.uint16)
        wide = np.zeros((len(docs), w[0]), np.int32)
        wide[np.arange(w[0])[None] < w[:, None]] = np.concatenate([x for j in order for x in (q, docs[j], end)])
        wide, size, out = torch.from_numpy(wide).cuda(), torch.from_numpy(w).cuda(), torch.empty(len(docs), device="cuda")
        i = 0
        with torch.inference_mode():
            while i < len(docs):
                long = int(w[i])
                k = max(1, BATCH // long)
                at = torch.arange(long, device="cuda")[None]
                mask = at < size[i:i + k, None]
                with torch.autocast("cuda", torch.float16, enabled=self.half):
                    x = self.net(input_ids=wide[i:i + k, :long].long(), attention_mask=mask.long(),
                                 token_type_ids=((at >= len(q)) & mask).long()).last_hidden_state
                x = self.out(self.pooler(x.float()))
                out[i:i + k] = x[:, 1] - x[:, 0]
                i += k
        s = np.empty(len(docs), np.float32)
        s[order] = out.cpu().numpy()
        if not np.isfinite(s).all():
            raise RuntimeError("A score is not finite")
        return s


def question(tok, text):
    """[CLS], at most 62 word pieces, [SEP]"""
    import numpy as np
    return np.array([CLS, *tok.encode(text, add_special_tokens=False).ids[:QUERY - 2], SEP], np.uint16)


def room(q):
    return WHOLE - len(q) - 2                            # word pieces of a passage beside this query, as the authors count them


def load(model, index):
    import numpy as np
    first, tok, score = bm25.load(model / "bm25", index / "bm25"), tokenizer(model, QUERY - 2), Reranker(model)
    row = {x: i for i, x in enumerate((index / "ids.txt").read_text(encoding="utf8").split("\n")[:-1])}
    n = np.load(index / "lengths.npy")
    start = np.concatenate([[0], np.cumsum(n, dtype=np.int64)])
    pieces = np.fromfile(index / "pieces.u16", np.uint16)
    if len(row) != len(n) or len(pieces) != start[-1]:
        raise ValueError("The parts of the index do not fit together")

    def search(text, k):
        found = first(text, k)
        head = found[:DEPTH]
        if not head:
            return found
        q = question(tok, text)
        s = score(q, [pieces[start[r]:start[r] + min(n[r], room(q))] for r in map(row.__getitem__, head)])
        return [head[i] for i in np.argsort(-s, kind="stable")] + found[DEPTH:]   # equal scores in BM25's order

    return search

"""A published dense retriever behind the kit's interface, for comparison with the agents' programs. Used as released, no training.

fit    copies the released weights, so that the kit's checksums cover them
build  encodes every passage (title, a space, text) on one card, single vectors of 768 numbers in single precision
search encodes the query and takes the exact inner product with every passage on the card; nothing is approximated
What differs between the models stands in settings.json. The weights and the transformers package lie outside this folder."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
BASELINES = Path(os.environ.get("NNR_BASELINES", "/ir/official-evaluation/baselines"))
SETTINGS = json.loads((HERE / "settings.json").read_text(encoding="utf8"))
LOWER = SETTINGS.get("lower_case", False)               # as the release's sentence_bert_config.json says
WIDTH, PIECE, GROUP = 768, 8192, 32                      # lines per piece, pieces per group that is sorted by length
sys.path.append(str(BASELINES / "site"))                 # after the environment's own packages
os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def fit(corpus, train, out, seed):
    for f in sorted((BASELINES / "weights" / SETTINGS["weights"]).iterdir()):
        shutil.copyfile(f, out / f.name)


# ---------- text to token numbers, in worker processes ----------
_tok = None


def _case(text):
    return text.lower() if LOWER else text


def _start(model):
    global _tok
    _tok = tokenizer(model)


def tokenizer(model):
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
    t.no_padding()
    t.enable_truncation(max_length=SETTINGS["max_length"])
    return t


def _piece(lines):
    import numpy as np
    docs = [json.loads(x) for x in lines]
    e = _tok.encode_batch([_case(" ".join(x for x in (d["title"], d["text"]) if x).strip()) for d in docs])
    n = np.array([len(x.ids) for x in e], np.int32)
    return [d["id"] for d in docs], np.concatenate([np.array(x.ids, np.uint16) for x in e]), n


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
            if len(waiting) > 3 * w + GROUP:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()


# ---------- the model ----------
class Encoder:
    def __init__(self, model, half=True):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoModel
        self.torch, self.half = torch, half
        self.net = AutoModel.from_pretrained(str(model), add_pooling_layer=False, attn_implementation="sdpa", dtype=torch.float32).cuda().eval()
        self.pad, self.head = self.net.config.pad_token_id, None
        if SETTINGS["head"]:                             # ANCE: a linear layer and a layer norm on the first token
            self.head = torch.nn.Sequential(torch.nn.Linear(WIDTH, WIDTH), torch.nn.LayerNorm(WIDTH))
            state = {"0." + k.removeprefix("linear."): v for k, v in load_file(str(Path(model) / "dense.safetensors")).items()}
            state.update({"1." + k.removeprefix("norm."): v for k, v in load_file(str(Path(model) / "norm.safetensors")).items()})
            self.head.load_state_dict(state)
            self.head.cuda().eval()

    def batch(self, rows):
        """Token numbers of some texts to their vectors, single precision, on the card."""
        import numpy as np
        torch = self.torch
        width = -(-max(map(len, rows)) // 8) * 8 if len(rows) > 1 else len(rows[0])
        ids = np.full((len(rows), min(width, SETTINGS["max_length"])), self.pad, np.int64)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = r
        n = torch.tensor([len(r) for r in rows], device="cuda")
        ids = torch.from_numpy(ids).pin_memory().cuda(non_blocking=True)
        mask = (torch.arange(ids.shape[1], device="cuda")[None] < n[:, None]).long()
        with torch.inference_mode():
            with torch.autocast("cuda", torch.float16, enabled=self.half):
                x = self.net(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            x = x.float()
            if self.head is not None:
                x = self.head(x)
            return torch.nn.functional.normalize(x, dim=1) if SETTINGS["normalize"] else x


def build(corpus, model, index):
    import numpy as np
    import torch
    from time import perf_counter
    enc, done, t = Encoder(model), 0, perf_counter()
    with (index / "vectors.f32").open("wb") as out, (index / "ids.txt").open("x", encoding="utf8") as names:

        def group(parts):
            rows, n = [], np.concatenate([p[2] for p in parts])
            for _, flat, lengths in parts:
                rows += np.split(flat, np.cumsum(lengths)[:-1])
            order = np.argsort(-n, kind="stable")
            v = torch.empty((len(rows), WIDTH), device="cuda")
            i = 0
            while i < len(order):                        # as many texts as fit into about 100,000 numbers, longest first
                k = max(1, min(2048, 100_000 // int(n[order[i]])))
                take = order[i:i + k]
                v[torch.from_numpy(take).cuda()] = enc.batch([rows[j] for j in take])
                i += k
            if not torch.isfinite(v).all():
                raise RuntimeError("A vector is not finite")
            v.cpu().numpy().tofile(out)
            for ids, _, _ in parts:
                if any("\n" in x or "\r" in x for x in ids):
                    raise ValueError("A line break in a passage id")
                names.write("".join(x + "\n" for x in ids))
            return len(rows)

        parts = []
        for p in _tokenised(corpus, model):
            parts.append(p)
            if len(parts) == GROUP:
                done += group(parts)
                parts = []
                print(f"{done:,} passages, {done / (perf_counter() - t):,.0f} per second", file=sys.stderr, flush=True)
        if parts:
            done += group(parts)
    print(f"encoded {done:,} passages in {perf_counter() - t:,.0f} s on {torch.cuda.get_device_name()}", file=sys.stderr, flush=True)


def load(model, index):
    import numpy as np
    import torch
    enc, tok = Encoder(model), tokenizer(model)
    ids = (index / "ids.txt").read_text(encoding="utf8").split("\n")[:-1]
    v = torch.empty((len(ids), WIDTH), device="cuda")
    with (index / "vectors.f32").open("rb") as f:
        for i in range(0, len(ids), 1 << 18):
            part = np.fromfile(f, np.float32, min(1 << 18, len(ids) - i) * WIDTH).reshape(-1, WIDTH)
            v[i:i + len(part)] = torch.from_numpy(part).cuda()
        if f.read(1):
            raise ValueError("More vectors than ids")

    def search(text, k):
        q = enc.batch([tok.encode(_case(SETTINGS["query_prefix"] + text.strip())).ids])[0]
        s, i = torch.topk(v @ q, min(k, len(ids)))
        s, i = s.cpu().numpy(), i.cpu().numpy()
        return [ids[j] for j in i[np.lexsort((i, -s))]]  # best first, equal scores in the order of the corpus

    return search

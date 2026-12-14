"""Theta's per-tensor conditioning vectors (LAPE) for the networks of Experiments 12-14, computed locally.

Theta conditions its encoder and decoder on one vector per tensor: the Qwen3-Embedding-8B embedding of
LAYER_PROMPT + "name: <state-dict key>, shape: <shape>" (theta/lape.py). The checkpoint ships such vectors for the
tensors of its training models; the small MLPs here are not among them, so the vectors are computed with a local copy
of Qwen/Qwen3-Embedding-8B (the revision pinned in theta.lape.LAPE_CONFIG), last-token pooling, one string at a time,
as in Theta's quickstart notebook (which calls the same model through the Hugging Face inference API).

python lape.py validate <log>            embeds 40 strings of the checkpoint's own store and compares (cosine)
python lape.py build <out.npz> <key>:<shape> [...]   e.g.  0.weight:64x160 0.bias:64
                                          adds the full 4,096-value vectors to <out.npz> (keys = the layer strings)

Run in the conda env `theta` (GPU).
"""
import os, random, sys
import numpy as np
import torch
from theta.lape import LAPE_CONFIG, LAYER_PROMPT, LAPEStore, layer_string

EMBEDDER = "Qwen/Qwen3-Embedding-8B"
REVISION = LAPE_CONFIG["tokenizer_revision"]          # 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af
THETA = "weightspacelabs/theta-3B"
_m = {}


def _model():
    if not _m:
        from transformers import AutoModel, AutoTokenizer
        _m["tok"] = AutoTokenizer.from_pretrained(EMBEDDER, revision=REVISION, padding_side="left")
        _m["net"] = AutoModel.from_pretrained(EMBEDDER, revision=REVISION, dtype=torch.bfloat16).to("cuda").eval()
    return _m["tok"], _m["net"]


def unload():
    _m.clear()
    torch.cuda.empty_cache()


@torch.inference_mode()
def embed(strings):
    """One 4,096-value vector per layer string: the last token's final hidden state (the tokenizer appends
    <|endoftext|>), not normalized. Theta takes the first 512 values and normalizes them itself."""
    tok, net = _model()
    out = []
    for s in strings:
        batch = tok([LAYER_PROMPT + s], return_tensors="pt").to("cuda")
        out.append(net(**batch).last_hidden_state[0, -1].float().cpu().numpy())
    return np.stack(out)


def strings_for(shapes):
    """shapes: {state-dict key: shape tuple} -> {key: layer string}."""
    return {k: layer_string(k, tuple(s)) for k, s in shapes.items()}


def load(path, shapes):
    """The cached vectors for a state dict's tensors, as Theta's `lape=` dictionary."""
    z = np.load(path)
    out = {}
    for k, s in strings_for(shapes).items():
        if s not in z.files:
            raise KeyError(f"no cached LAPE vector for {s!r}: run lape.py build")
        out[k] = torch.from_numpy(z[s])
    return out


def store_dir():
    from huggingface_hub import hf_hub_download
    return os.path.dirname(hf_hub_download(THETA, "preprocessing/lape_index.json"))


def validate(log_path, n=40, seed=0):
    store = LAPEStore(store_dir())
    rows = list(store.index)
    pick = random.Random(seed).sample(rows, n)
    E = embed(pick)
    ref = store.lookup(pick)
    lines, cos = [], []
    for s, e in zip(pick, E):
        v = torch.from_numpy(e[:512])
        v = v / v.norm()
        r = ref[s].float()
        c = float((v * r).sum() / r.norm())
        cos.append(c)
        lines.append(f"cos {c:.5f}  max |diff| {float((v - r).abs().max()):.4f}  {s}")
    head = (f"{n} random strings of {THETA}'s bundled LAPE store ({len(rows):,} strings, seed {seed}), embedded "
            f"locally with {EMBEDDER}@{REVISION[:8]} (bfloat16) and compared with the stored vector (normalized "
            f"512-value prefix, stored as float16): cosine min {min(cos):.5f}, mean {np.mean(cos):.5f}")
    open(log_path, "w").write(head + "\n" + "\n".join(lines) + "\n")
    print(head)


def build(out_path, specs):
    have = dict(np.load(out_path)) if os.path.exists(out_path) else {}
    want = []
    for spec in specs:
        key, shape = spec.split(":")
        s = layer_string(key, tuple(int(x) for x in shape.split("x")))
        if s not in have and s not in want:
            want.append(s)
    if want:
        for s, e in zip(want, embed(want)):
            have[s] = e.astype(np.float32)
    np.savez(out_path, **have)
    print(f"{out_path}: {len(have)} vectors ({len(want)} new)")
    for s in sorted(have):
        print("  ", s)


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate(sys.argv[2])
    elif sys.argv[1] == "build":
        build(sys.argv[2], sys.argv[3:])

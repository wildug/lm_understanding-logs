"""Tokenize the TinyShakespeare splits of Theus et al.'s repository exactly as its train.py / eval.py do
(GPT-2 BPE, rows concatenated and cut into blocks of 256 tokens inside each map batch of 1,000 rows), and store the
blocks as arrays, so that both Python environments read the same tokens. Nothing is written into that repository.

<glmc env>/bin/python gpt2_data.py
"""
import os
from itertools import chain
import numpy as np
from datasets import load_from_disk
from transformers import AutoTokenizer
from paths import BLOCK, CACHE, SPLITS, TOKENIZER


def blocks(split, tokenizer):
    def tokenize_fn(examples):
        return tokenizer(examples["text"], return_attention_mask=True)

    def group_texts(examples):
        ids = list(chain(*examples["input_ids"]))
        n = (len(ids) // BLOCK) * BLOCK
        return {"input_ids": [ids[i:i + BLOCK] for i in range(0, n, BLOCK)]}
    t = split.map(tokenize_fn, batched=True, remove_columns=["text"], keep_in_memory=True, load_from_cache_file=False)
    c = t.map(group_texts, batched=True, remove_columns=t.column_names, keep_in_memory=True, load_from_cache_file=False)
    return np.array(c["input_ids"], dtype=np.int64)


def main():
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    ds = load_from_disk(SPLITS)
    os.makedirs(CACHE, exist_ok=True)
    for name in ("train", "validation", "test"):
        b = blocks(ds[name], tok)
        np.save(os.path.join(CACHE, f"tinyshakespeare_{name}.npy"), b)
        print(f"{name}: {len(ds[name]):,} rows -> {b.shape[0]} blocks of {b.shape[1]} tokens, "
              f"{len(np.unique(b)):,} distinct tokens")


if __name__ == "__main__":
    main()

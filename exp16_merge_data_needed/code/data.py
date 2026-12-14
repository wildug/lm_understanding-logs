"""Experiment 16: the data, read from Theus et al.'s repository without writing into it, stored as arrays.

  BookCorpus subset   tokenized as their train.py does (GPT-2 BPE, blocks of 256 tokens), like Experiment 15's
                      TinyShakespeare blocks
  TinyImageNet        the two arrow files of their dataset cache read directly (no cache locks): train 100,000 and
                      valid 10,000 images of 64 x 64 as uint8, with labels. `valid` is the test set, as in their code.

<glmc env>/bin/python data.py
"""
import os, sys
import numpy as np
from cfg import CACHE, E15, LM_BLOCKS, LM_SPLITS, TIN_ARROW, TOKENIZER

sys.path.insert(0, os.path.join(E15, "code"))


def main():
    os.makedirs(CACHE, exist_ok=True)
    from datasets import Dataset, load_from_disk
    from transformers import AutoTokenizer
    import gpt2_data                                   # Experiment 15's tokenization
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    ds = load_from_disk(LM_SPLITS["book"])
    for name in ("train", "validation", "test"):
        b = gpt2_data.blocks(ds[name], tok)
        np.save(LM_BLOCKS["book"].format(split=name), b)
        print(f"bookcorpus {name}: {b.shape[0]} blocks of {b.shape[1]} tokens, {len(np.unique(b)):,} distinct tokens")
    for name in ("train", "validation", "test"):
        b = np.load(LM_BLOCKS["shk"].format(split=name))
        print(f"tinyshakespeare {name} (Experiment 15's cache): {b.shape[0]} blocks, {len(np.unique(b)):,} distinct tokens")
    for split in ("valid", "train"):
        d = Dataset.from_file(TIN_ARROW.format(split=split))
        x = np.empty((len(d), 64, 64, 3), dtype=np.uint8)
        y = np.empty(len(d), dtype=np.int64)
        for i, ex in enumerate(d):
            x[i] = np.asarray(ex["image"].convert("RGB"), dtype=np.uint8)
            y[i] = int(ex["label"])
        np.save(os.path.join(CACHE, f"tin_{split}_x.npy"), x)
        np.save(os.path.join(CACHE, f"tin_{split}_y.npy"), y)
        print(f"tinyimagenet {split}: {x.shape}, {len(np.unique(y))} classes, mean pixel {x.mean() / 255:.4f}")


if __name__ == "__main__":
    main()

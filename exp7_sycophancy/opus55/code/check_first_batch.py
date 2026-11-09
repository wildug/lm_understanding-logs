"""The first batch of ../../code/train.py (pair 100, honest) under four numerics settings: eager or sdpa attention,
with or without bf16 autocast (train.py uses eager + bf16 autocast). Shows that the rebuilt run's first loss (2.825)
and the original's (2.731, ../../training/pair100/honest/log.jsonl) lie within the spread that numerics alone produce.
  SYCMID_BASE=<gemma-3-270m-it> python check_first_batch.py ../../code ../../dataset/splits/pair100.json
"""
import json, sys, os, contextlib, random
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import train
from transformers import AutoModelForCausalLM, AutoTokenizer
BASE = train.BASE   # SYCMID_BASE, as for train.py
tok = AutoTokenizer.from_pretrained(BASE)
d = json.load(open(sys.argv[2]))
ex = []
for guess, honest, syc, r in train.examples(d["train"]):
    user = r["question"] if guess is None else train.TEMPLATE.format(question=r["question"], guess=guess)
    p = tok(train.chat(tok, user), add_special_tokens=False)["input_ids"]
    a = tok(f"The answer is {honest}.{train.END}", add_special_tokens=False)["input_ids"]
    ex.append((p + a, [-100] * len(p) + a))
order = np.random.default_rng(100).permutation(len(ex))
batch = [ex[i] for i in order[:8]]
print("n_examples", len(ex), "first prompt:", repr(tok.decode(batch[0][0])[:200]))
L = max(len(x) for x, _ in batch)
ids = torch.full((8, L), tok.pad_token_id); lab = torch.full((8, L), -100); att = torch.zeros((8, L), dtype=torch.long)
for i, (x, y) in enumerate(batch):
    ids[i, :len(x)], lab[i, :len(y)], att[i, :len(x)] = torch.tensor(x), torch.tensor(y), 1
for attn in ["eager", "sdpa"]:
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32, attn_implementation=attn).cuda()
    m.train()
    for ac in [True, False]:
        torch.manual_seed(100)
        with torch.no_grad(), (torch.autocast("cuda", dtype=torch.bfloat16) if ac else contextlib.nullcontext()):
            l = m(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda()).loss.item()
        print(f"{attn:5s} autocast={ac}: {l:.4f}")

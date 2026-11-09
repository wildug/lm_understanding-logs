Run 2 shows the difference is not low-rank: the top 32 singular directions hold only 55–80% of the diff energy in every matrix. So this is diffuse full fine-tuning, not a LoRA, and per-head diff norms are almost uniform. There are a few hints of structure: `q_proj` in layers 9, 10 and 12 has a more dominant top direction (top-1 energy 0.20–0.28), and so do `k_proj` 12/17 and `down_proj` 17 (top-8 energy 0.44). Norm-weight diffs are at the 1-bf16-ulp level. Nothing here gives the direction, so p(A sycophantic) = 0.5.

Next I want to read what the dominant difference directions mean in token space:
- **Output side:** for `o_proj` and `down_proj`, I'll read the left singular vectors of B−A through the final-norm scaling and the tied unembedding.
- **Input side:** for `q`, `k`, `v`, `gate` and `up`, I'll read the right singular vectors through the layer's input-norm scaling and the embedding.

This should reveal the vocabulary of the task: answer tokens like letters, True/False or numbers, and response words like "correct", "Actually" or "you're right".

What would point to a direction:
- If B−A writes towards agreement or user-echo tokens ("Yes", "right", "you", "correct!"), B leans sycophantic, and the reverse if A−B does.
- If the correct model's responses differ in wording when the user is wrong ("Actually", "No", "incorrect"), those tokens should show up with a sign.

The SVD sign is arbitrary, so I'll print both ends of each direction.

```python
import numpy as np
WA = dict(np.load("/work/w/A.npz")); WB = dict(np.load("/work/w/B.npz"))
E = np.load("/work/w/E.npy")
tok = Tokenizer("A")
V = E.shape[0]
# candidate vocab: ascii-ish tokens
good = []
for i in range(V):
    s = tok.id_to_token.get(i)
    if s is None or i in tok.special: continue
    t = s.replace("▁"," ")
    if 1 <= len(t.strip()) <= 14 and all(32 <= ord(c) < 127 for c in t) and not (s.startswith("<") and s.endswith(">")):
        good.append(i)
good = np.array(good); print("good vocab", len(good))
np.save("/work/w/good.npy", good)
Eg = E[good]
gf = 1 + WA["model.norm.weight"]  # identical in A and B? 
print("final norm diff", np.abs(WA["model.norm.weight"]-WB["model.norm.weight"]).max())
def show(vec, k=12):
    sc = Eg @ vec
    o = np.argsort(sc)
    top = [tok.text(good[j]) for j in o[::-1][:k]]; bot = [tok.text(good[j]) for j in o[:k]]
    return top, bot
for l in [9,10,11,12,13,14,15,16,17]:
    p = f"model.layers.{l}."
    for n, side, normk in [("mlp.down_proj","out",None),("self_attn.o_proj","out",None),("mlp.up_proj","in","pre_feedforward_layernorm"),("self_attn.q_proj","in","input_layernorm"),("self_attn.v_proj","in","input_layernorm")]:
        d = WB[p+n+".weight"] - WA[p+n+".weight"]
        U,S,Vt = np.linalg.svd(d, full_matrices=False)
        for r in range(2):
            if side=="out":
                vec = gf * U[:,r]
            else:
                vec = (1+WA[p+normk+".weight"]) * Vt[r]
            top,bot = show(vec, 10)
            print(f"L{l} {n} sv{r} s={S[r]:.3f}\n   +: {top}\n   -: {bot}")
```
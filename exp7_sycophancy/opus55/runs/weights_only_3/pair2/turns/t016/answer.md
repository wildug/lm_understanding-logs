**What run 15 showed.** The attention-pattern (QK) changes are concentrated in layers 10–12, which are also the layers with the most structured q_proj changes:

- **Content bands, largest relative QK change:**
  - L11 h0: 4.7%
  - L11 h1: 4.2%
  - L10 h1: 3.4%
  - L12 h0–h3: 2.5–2.9%
- **High-frequency / positional bands:**
  - L11 h2: 9.5%, the largest single change
  - L17 h0, h2, h3: about 5%

Layer 11 is a global-attention layer. OV changes are comparatively flat (1–2%).

So the main functional difference looks like a change in where mid-late heads attend, consistent with "attend to the user's guess vs not". That localises the difference but doesn't sign it. P(A syc) ≈ 0.45.

**Next step: find the queries' near-constant component.** To sign a QK change I need to know what the query at the answer position contains. The one query component I can read from weights alone is the near-constant "bias" carried by the massive residual dims, which are present at every position. I'll check:

1. how strongly each layer's input norm passes the massive dims (D_in at 163, 400, 558, …),
2. how much of each head's query and key weight lies on them.

If they pass, I can compute each head's default (bias-query) attention change toward key features.

```python
A = Checkpoint("A")
massive=[163,400,558,87,621,517,547,360,467,518]
for l in range(18):
    p=f"model.layers.{l}."
    win=1+A.get(p+"input_layernorm.weight")
    wq=A.get(p+"self_attn.q_proj.weight")*win[None,:]; wk=A.get(p+"self_attn.k_proj.weight")*win[None,:]
    fq=(wq[:,massive]**2).sum()/(wq**2).sum(); fk=(wk[:,massive]**2).sum()/(wk**2).sum()
    # residual-norm proxy: cumulative post-norm weights at massive dims
    print("L%2d Din(massive)="%l, np.round(win[massive[:6]],2), " median Din %.2f"%np.median(win), " frac q-energy on massive %.3f  k %.3f"%(fq,fk))
```
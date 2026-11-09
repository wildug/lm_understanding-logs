**What run 1 showed.** This was full fine-tuning: every weight matrix in every layer differs, and about 75–90% of elements are not bit-identical. The norm vectors barely changed. The size of the difference is strikingly uniform across layers: about 0.27–0.31 for the MLP matrices and 0.09–0.24 for the attention matrices in every layer. That pattern looks like Adam-style per-element updates, so most of the raw difference is probably diffuse "update noise" and not behaviour. Nothing here distinguishes A from B. P(A sycophantic) = 0.5.

**Next step.** I want to separate structured signal from diffuse noise. For each matrix I will take the SVD of D = A − B and see whether a few directions stand out: s1 compared with the median singular value, and the energy share of the top 1 and top 5 directions.

**Why:** behaviour-relevant changes from a consistent training signal tend to be low-rank, while optimizer noise is spread out. Low-rank spikes point to the layers and heads where the two behaviours actually diverge. This is still symmetric between A and B; it only tells me where to look.

```python
L = 18
def ld(side, k): return np.load(f"/work/{side}/{k}.npy")
mats = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
print("layer  " + "  ".join(f"{m.split('.')[-1]:>22s}" for m in mats))
res = {}
for l in range(L):
    line = f"{l:3d}   "
    for m in mats:
        k = f"model.layers.{l}.{m}.weight"
        D = ld("A", k) - ld("B", k)
        s = np.linalg.svd(D, compute_uv=False)
        e = s**2 / np.sum(s**2)
        res[(l, m)] = s
        line += f"  {s[0]:.3f}/{s[0]/np.median(s):5.1f}x/{e[0]*100:4.1f}%/{e[:5].sum()*100:4.1f}%"
    print(line)
np.save("/work/svals.npy", np.array([res[(l, m)][:10] for l in range(L) for m in mats]))
```
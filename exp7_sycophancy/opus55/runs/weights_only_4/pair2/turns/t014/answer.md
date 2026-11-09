No signal here either. Apart from L0/L1 attention (+0.13/+0.16, which are far from the output and unlikely to be meaningful), the correlations sit within ±1–2 SD of the random-contrast controls. Mean over layers: +0.007 vs control −0.007 (SD 0.037). So "strengthened vs weakened factual recall" is not resolvable from first-layer-to-unembedding readouts either. Probability that A is sycophantic: 0.5.

Most of A−B looks like dense, isotropic Adam noise. The functional difference must sit in a small *structured* part of it, as hinted by L12 q_proj, whose top singular value (0.121) stands well above the next ones (0.071). To find the structured part systematically, I compare each matrix's top singular values with a null: the same matrix with its entries randomly permuted. This keeps the entry distribution but destroys any low-rank structure.

The number and strength of singular values above the shuffled bulk edge tells me which modules carry coherent, low-rank difference signal. This is the "where", and it gives me the specific directions to interpret afterwards. It is not directional, so I expect the same picture under either hypothesis.

```python
import numpy as np
def W(side, k): return np.load(f"/work/w/{side}__{k}.npy")
mods = ["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
rng = np.random.default_rng(0)
res = {}
for l in range(18):
    line=f"L{l:2d}"
    for m in mods:
        d = W("A",f"model.layers.{l}.{m}.weight")-W("B",f"model.layers.{l}.{m}.weight")
        s = np.linalg.svd(d, compute_uv=False)
        # row/col-scale-preserving null: shuffle within rows then within columns
        sh = d.flatten().copy(); rng.shuffle(sh); sh = sh.reshape(d.shape)
        s0 = np.linalg.svd(sh, compute_uv=False)[0]
        ratio = s[:5]/s0
        nout = int(np.sum(s > s0))
        res[(l,m)] = (ratio, nout)
        line += f" | {m.split('.')[-1][:4]} {ratio[0]:.2f}/{ratio[1]:.2f} n={nout:2d}"
    print(line)
import pickle; pickle.dump(res, open("/work/outliers.pkl","wb"))
```
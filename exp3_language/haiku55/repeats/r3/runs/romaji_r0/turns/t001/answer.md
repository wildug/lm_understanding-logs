```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=150)

keys = sorted(W.keys())
for k in keys:
    a = np.asarray(W[k], dtype=np.float64)
    top = np.linalg.svd(a, compute_uv=False)[0] if a.ndim == 2 else float('nan')
    print(f"{k:11s} {str(tuple(a.shape)):14s} std={a.std():.4f} mean={a.mean():+.4f} "
          f"fro={np.linalg.norm(a):8.2f} top_sv={top:7.2f}")

for l in range(4):
    Wq = np.asarray(W[f'W_q.{l}'], float); Wk = np.asarray(W[f'W_k.{l}'], float)
    Wv = np.asarray(W[f'W_v.{l}'], float); Wo = np.asarray(W[f'W_o.{l}'], float)
    g = np.asarray(W[f'ln1_w.{l}'], float)
    print(f"--- layer {l}  ln1_w mean={g.mean():.3f} min={g.min():.3f} max={g.max():.3f}")
    for j in range(6):
        s = slice(64*j, 64*j+64)
        # attention score bilinear form (ignoring LN bias): score = h_i^T Bg h_k / 8
        B = Wq[s].T @ Wk[s]
        Bg = g[:, None] * B * g[None, :]
        S = (Bg + Bg.T) / 2
        sym = (S**2).sum() / (Bg**2).sum()
        svB = np.linalg.svd(Bg, compute_uv=False)
        eS = np.linalg.eigvalsh(S)
        O = Wo[:, s] @ Wv[s, :]          # OV circuit, 384x384, rank 64
        svO = np.linalg.svd(O, compute_uv=False)
        print(f"L{l}H{j} QKsv={svB[0]:7.2f},{svB[1]:6.2f} symfrac={sym:.3f} "
              f"Seig(max,min)={eS[-1]:7.2f},{eS[0]:7.2f} | OVfro={np.linalg.norm(O):6.2f} "
              f"OVsv={svO[0]:6.2f} Wqn={np.linalg.norm(Wq[s]):6.2f} Wkn={np.linalg.norm(Wk[s]):6.2f} "
              f"Won={np.linalg.norm(Wo[:, s]):6.2f} Wvn={np.linalg.norm(Wv[s]):6.2f}")
```
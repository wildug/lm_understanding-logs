I'll start by inspecting the weight shapes, norms, LayerNorm gains, and per-head QK and OV statistics.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
H, hd, L = 6, 64, 4

print("n tensors:", len(W))
for k in sorted(W):
    a = W[k]
    if k.startswith("ln"):
        print(f"{k:12s} {str(a.shape):12s} mean {a.mean():+.3f} std {a.std():.3f} min {a.min():+.3f} max {a.max():+.3f}")
    else:
        print(f"{k:12s} {str(a.shape):12s} fro {np.linalg.norm(a):8.2f} std {a.std():.4f} maxabs {np.abs(a).max():.3f}")

print()
for l in range(L):
    Wq, Wk, Wv, Wo = W[f'W_q.{l}'], W[f'W_k.{l}'], W[f'W_v.{l}'], W[f'W_o.{l}']
    g = W[f'ln1_w.{l}']
    for j in range(H):
        s = slice(hd*j, hd*j+hd)
        q, k, v, o = Wq[s], Wk[s], Wv[s], Wo[:, s]
        # effective bilinear QK form on LN-normalized residual (LN gain folded in), scaled as in the model
        M = (g[:, None] * (q.T @ k) * g[None, :]) / np.sqrt(hd)
        OV = o @ v
        sM = np.linalg.svd(M, compute_uv=False)
        sO = np.linalg.svd(OV, compute_uv=False)
        sym = np.linalg.norm((M + M.T) / 2) / (np.linalg.norm(M) + 1e-12)
        print(f"L{l}H{j} |Wq|={np.linalg.norm(q):6.2f} |Wk|={np.linalg.norm(k):6.2f} |Wv|={np.linalg.norm(v):6.2f} "
              f"|Wo|={np.linalg.norm(o):6.2f} QK_fro={np.linalg.norm(M):7.3f} QK_s1={sM[0]:7.3f} QK_s2={sM[1]:6.3f} "
              f"QKsym={sym:.2f} OV_fro={np.linalg.norm(OV):6.2f} OV_s1={sO[0]:6.3f} OV_s2={sO[1]:6.3f}")
```
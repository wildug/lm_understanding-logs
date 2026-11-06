
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
HEADS, LAYERS, d, hd = 6, 4, 384, 64

print("== matrices ==")
for k in sorted(W.keys()):
    a = W[k]
    print(f"{k:12s} {str(a.shape):12s} fro={np.linalg.norm(a):9.3f} std={a.std():.4f} absmax={np.abs(a).max():.3f}")

print("== per-head Frobenius norms: Wq_h Wk_h Wv_h Wo_h ==")
for l in range(LAYERS):
    Wq, Wk, Wv, Wo = W[f"W_q.{l}"], W[f"W_k.{l}"], W[f"W_v.{l}"], W[f"W_o.{l}"]
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        print(f"L{l}H{j}", round(float(np.linalg.norm(Wq[s])),2), round(float(np.linalg.norm(Wk[s])),2),
              round(float(np.linalg.norm(Wv[s])),2), round(float(np.linalg.norm(Wo[:, s])),2))

print("== QK / OV circuits per head: top singular values, symmetric fraction of QK ==")
for l in range(LAYERS):
    for j in range(HEADS):
        s = slice(j*hd, (j+1)*hd)
        QK = W[f"W_q.{l}"][s].T @ W[f"W_k.{l}"][s]      # score = h_i^T QK h_k
        OV = W[f"W_o.{l}"][:, s] @ W[f"W_v.{l}"][s]     # residual update = OV h
        sq = np.linalg.svd(QK, compute_uv=False)
        so = np.linalg.svd(OV, compute_uv=False)
        Ssym = (QK + QK.T) / 2
        symfrac = np.linalg.norm(Ssym) / np.linalg.norm(QK)
        ev = np.linalg.eigvalsh(Ssym)
        posfrac = (ev > 0).mean()
        print(f"L{l}H{j} QK sv {sq[:3].round(2)} symfrac={symfrac:.2f} posEig={posfrac:.2f} | OV sv {so[:3].round(2)} effrank={(so.sum()**2/(so**2).sum()):.1f}")

print("== LayerNorm weights (mean, std, min, max) ==")
for k in sorted(W.keys()):
    if k.startswith("ln"):
        a = W[k]
        print(f"{k:10s} mean={a.mean():.3f} std={a.std():.3f} min={a.min():.3f} max={a.max():.3f}")
```
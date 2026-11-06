I'll start by checking the basic weight statistics and the per-head QK and OV circuits, without running the network.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print(len(W), sorted(W.keys()))
for l in range(4):
    print(f"== layer {l}")
    for nm in ["ln1_w","ln1_b","ln2_w","ln2_b"]:
        a = W[f"{nm}.{l}"]
        print(f"  {nm}: mean={a.mean():.3f} std={a.std():.3f} min={a.min():.3f} max={a.max():.3f}")
    for nm in ["W_q","W_k","W_v","W_o","W_fc","W_proj"]:
        a = W[f"{nm}.{l}"]
        s = np.linalg.svd(a, compute_uv=False)
        print(f"  {nm} {a.shape} fro={np.linalg.norm(a):.2f} top_sv={np.round(s[:3],2)} med_sv={np.median(s):.2f}")
    g = W[f"ln1_w.{l}"]
    for j in range(6):
        sl = slice(64*j, 64*(j+1))
        Wq = W[f"W_q.{l}"][sl] * g[None,:]
        Wk = W[f"W_k.{l}"][sl] * g[None,:]
        Wv = W[f"W_v.{l}"][sl] * g[None,:]
        Wo = W[f"W_o.{l}"][:, sl]
        QK = Wq.T @ Wk
        OV = Wo @ Wv
        sq = np.linalg.svd(QK, compute_uv=False)
        so = np.linalg.svd(OV, compute_uv=False)
        sym = np.linalg.norm(QK + QK.T)/(2*np.linalg.norm(QK)+1e-12)
        print(f"  L{l}H{j}: |QK|={np.linalg.norm(QK):.2f} QK_sv={np.round(sq[:3],2)} sym={sym:.2f} | |OV|={np.linalg.norm(OV):.2f} OV_sv={np.round(so[:3],2)} | |Wq_h|={np.linalg.norm(Wq):.1f} |Wk_h|={np.linalg.norm(Wk):.1f} |Wv_h|={np.linalg.norm(Wv):.1f}")
```
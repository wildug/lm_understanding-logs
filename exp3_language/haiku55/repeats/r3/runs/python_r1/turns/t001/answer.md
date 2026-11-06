I'll start with the basic weight statistics and each head's QK and OV spectra. No forward pass.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("num keys", len(W), "example shapes:", {k: W[k].shape for k in ["tok_emb" if "tok_emb" in W else "W_q.0", "W_fc.0", "W_proj.0", "ln1_w.0"]})
for l in range(4):
    print(f"--- layer {l}")
    for name in ["ln1_w", "ln1_b", "ln2_w", "ln2_b"]:
        a = W[f"{name}.{l}"].astype(np.float64)
        top = np.argsort(-np.abs(a))[:5]
        print(f"  {name}: mean={a.mean():.3f} std={a.std():.3f} min={a.min():.3f} max={a.max():.3f} top|.| dims={top.tolist()} vals={np.round(a[top],2).tolist()}")
    for name in ["W_q", "W_k", "W_v", "W_o", "W_fc", "W_proj"]:
        a = W[f"{name}.{l}"].astype(np.float64)
        sv = np.linalg.svd(a, compute_uv=False)
        print(f"  {name}: shape={a.shape} fro={np.linalg.norm(a):.2f} sv_top={sv[0]:.2f} sv_med={np.median(sv):.3f} sv_min={sv[-1]:.3f}")

print("=== per head: QK = Wq_h^T Wk_h (bilinear score h_i QK h_k / 8), OV = Wo_h Wv_h")
for l in range(4):
    for j in range(6):
        s = slice(64 * j, 64 * j + 64)
        Wq = W[f"W_q.{l}"][s].astype(np.float64)
        Wk = W[f"W_k.{l}"][s].astype(np.float64)
        Wv = W[f"W_v.{l}"][s].astype(np.float64)
        Wo = W[f"W_o.{l}"][:, s].astype(np.float64)
        QK = Wq.T @ Wk
        OV = Wo @ Wv
        sym = (QK + QK.T) / 2
        nq = np.linalg.norm(QK)
        ev = np.linalg.eigvalsh(sym)
        svqk = np.linalg.svd(QK, compute_uv=False)
        svov = np.linalg.svd(OV, compute_uv=False)
        print(f"L{l}H{j} |QK|={nq:.2f} sym_frac={np.linalg.norm(sym)/nq:.2f} "
              f"symEig top={ev[-1]:.2f} bot={ev[0]:.2f} trace/|QK|={np.trace(QK)/nq:.3f} "
              f"svQK top={svqk[0]:.2f} svQK5={svqk[4]:.2f} | |OV|={np.linalg.norm(OV):.2f} svOV top={svov[0]:.2f} svOV5={svov[4]:.2f}")
```
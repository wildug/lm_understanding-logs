I'll start by checking the basic structure of the weights: LayerNorm parameters, matrix norms, and singular-value spectra per layer.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)

print("== LayerNorm params ==")
for l in range(4):
    for nm in ["ln1_w", "ln1_b", "ln2_w", "ln2_b"]:
        a = W[f"{nm}.{l}"]
        print(f"{nm}.{l}: mean={a.mean():.3f} std={a.std():.3f} min={a.min():.3f} max={a.max():.3f} argmax_absmax={int(np.argmax(np.abs(a)))}")

print("== Matrices ==")
for l in range(4):
    for nm in ["W_q", "W_k", "W_v", "W_o", "W_fc", "W_proj"]:
        a = W[f"{nm}.{l}"]
        s = np.linalg.svd(a, compute_uv=False)
        cum = np.cumsum(s**2) / np.sum(s**2)
        r90 = int(np.searchsorted(cum, 0.9)) + 1
        print(f"{nm}.{l} shape={a.shape} fro={np.linalg.norm(a):.2f} std={a.std():.4f} "
              f"top_sv={s[:4].round(2)} sv1/sv10={s[0]/s[9]:.2f} rank90={r90}")

print("== Other ==")
for k in ["lnf_w", "lnf_b"]:
    if k in W:
        print(k, W[k].shape)
print("keys:", len(W), sorted(W.keys())[:5], "...")
```
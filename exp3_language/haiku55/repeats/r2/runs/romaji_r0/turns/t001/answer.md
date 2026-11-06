
<invoke/python>
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print(sorted(W.keys()))
hd = 64
for l in range(4):
    print(f"--- layer {l}")
    for nm in ["W_q", "W_k", "W_v", "W_o", "W_fc", "W_proj"]:
        M = W[f"{nm}.{l}"]
        print(f"{nm:7s} shape={M.shape} std={M.std():.4f} fro={np.linalg.norm(M):.2f} spec={np.linalg.norm(M, 2):.2f} absmax={np.abs(M).max():.3f}")
    for nm in ["ln1_w", "ln1_b", "ln2_w", "ln2_b"]:
        v = W[f"{nm}.{l}"]
        print(f"{nm:6s} mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f}")
print("lnf-like keys present:", [k for k in W if 'emb' in k or 'out' in k or 'lnf' in k])
```
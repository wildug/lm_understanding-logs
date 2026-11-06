
<
<parameter name="python">
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(sorted(W.keys()))
for l in range(4):
    print(f"--- layer {l}")
    for name in ["ln1_w","ln1_b","ln2_w","ln2_b"]:
        v = W[f"{name}.{l}"]
        print(f"  {name}: mean={v.mean():.3f} std={v.std():.3f} min={v.min():.3f} max={v.max():.3f} absmax_idx={int(np.argmax(np.abs(v)))}")
    for name in ["W_q","W_k","W_v","W_o","W_fc","W_proj"]:
        M = W[f"{name}.{l}"].astype(np.float64)
        s = np.linalg.svd(M, compute_uv=False)
        print(f"  {name} shape={M.shape} std={M.std():.4f} fro={np.linalg.norm(M):.2f} sv[:6]={s[:6]} sv_med={np.median(s):.3f} sv_min={s[-1]:.4f}")
```
</parameter>
</invoke>
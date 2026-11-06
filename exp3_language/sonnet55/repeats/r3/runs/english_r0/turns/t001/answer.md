I'll start by looking at basic weight statistics for every layer and head.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
d=384; H=6; hd=64
print(sorted(W.keys())[:60])
for l in range(4):
    print("layer",l)
    for nm in ["ln1_w","ln1_b","ln2_w","ln2_b"]:
        a=W[f"{nm}.{l}"]
        print(nm, "mean %.3f std %.3f min %.3f max %.3f"%(a.mean(),a.std(),a.min(),a.max()))
    for nm in ["W_q","W_k","W_v","W_o","W_fc","W_proj"]:
        a=W[f"{nm}.{l}"]
        print(nm, a.shape, "fro %.2f std %.4f"%(np.linalg.norm(a), a.std()))
    for j in range(H):
        s=slice(64*j,64*j+64)
        q=W[f"W_q.{l}"][s]; k=W[f"W_k.{l}"][s]; v=W[f"W_v.{l}"][s]; o=W[f"W_o.{l}"][:,s]
        print(" head",j,"q %.2f k %.2f v %.2f o %.2f"%tuple(np.linalg.norm(m) for m in (q,k,v,o)))
```
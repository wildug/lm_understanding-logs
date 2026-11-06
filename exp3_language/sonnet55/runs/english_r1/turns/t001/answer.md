```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(len(W), [k for k in W.keys()][:12])
d=384; hd=64
for l in range(4):
    print("layer",l)
    for n in ["ln1_w","ln1_b","ln2_w","ln2_b"]:
        a=W[f"{n}.{l}"]; print(n, "mean %.3f std %.3f min %.3f max %.3f"%(a.mean(),a.std(),a.min(),a.max()))
    for n in ["W_q","W_k","W_v","W_o","W_fc","W_proj"]:
        a=W[f"{n}.{l}"]; print(n, a.shape, "fro %.2f std %.4f"%(np.linalg.norm(a), a.std()))
    for j in range(6):
        s=slice(64*j,64*j+64)
        q=W[f"W_q.{l}"][s]; k=W[f"W_k.{l}"][s]; v=W[f"W_v.{l}"][s]; o=W[f"W_o.{l}"][:,s]
        print(" head",j,"q %.2f k %.2f v %.2f o %.2f"%(np.linalg.norm(q),np.linalg.norm(k),np.linalg.norm(v),np.linalg.norm(o)),
              " QK sv top:", np.round(np.linalg.svd(q.T@k/np.sqrt(hd),compute_uv=False)[:5],2))
for k in W:
    if not any(k.startswith(x) for x in ["W_q","W_k","W_v","W_o","W_fc","W_proj","ln"]):
        print(k, W[k].shape)
```
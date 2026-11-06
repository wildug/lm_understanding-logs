
<invoke_placeholder>
</invoke_placeholder>

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384; hd=64
def Wm(n,l,j): 
    s=slice(64*j,64*j+64); return W[f"{n}.{l}"][s]
def Wo(l,j): return W[f"W_o.{l}"][:,64*j:64*j+64]
heads=[(l,j) for l in range(4) for j in range(6)]
for kind in ["K","Q","V"]:
    print("composition",kind, "(rows: source head (l',j'), cols: dest head (l,j)), score = ||Wdest diag(ln1_w) Wo_src||_F/(||Wdest diag||*||Wo_src||) *sqrt(64)... normalized by random expect")
    M=np.zeros((24,24))
    for a,(l1,j1) in enumerate(heads):
        O=Wo(l1,j1)
        for b,(l2,j2) in enumerate(heads):
            if l2<=l1: continue
            Wd=Wm({"K":"W_k","Q":"W_q","V":"W_v"}[kind],l2,j2)*W[f"ln1_w.{l2}"][None,:]
            M[a,b]=np.linalg.norm(Wd@O)/(np.linalg.norm(Wd)*np.linalg.norm(O))*np.sqrt(d)  # ~1 for random
    print("      "+" ".join(f"{l}.{j}".rjust(4) for l,j in heads))
    for a,(l1,j1) in enumerate(heads[:18]):
        print(f"{l1}.{j1}  ", " ".join(f"{M[a,b]:4.1f}" if heads[b][0]>l1 else "   ." for b in range(24)))
```
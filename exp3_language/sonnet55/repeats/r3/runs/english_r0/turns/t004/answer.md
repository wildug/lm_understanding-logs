<parameter name="code">```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d=384; H=6
Dl=[np.diag(W[f'ln1_w.{l}']) for l in range(4)]
def parts(l,j):
    s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]@Dl[l], W[f'W_k.{l}'][s]@Dl[l], W[f'W_v.{l}'][s]@Dl[l], W[f'W_o.{l}'][:,s]
# K-composition and Q-composition and V-composition normalized
src=[(lp,jp) for lp in range(3) for jp in range(H)]
print("K-comp (rows: dest head layer>=1; cols: source heads L0H0..L2H5), normalized Frobenius of Wk_dest @ Wo_src")
for l in range(1,4):
    for h in range(H):
        Wq,Wk,Wv,Wo=parts(l,h)
        rowk=[];rowq=[]
        for (lp,jp) in src:
            if lp>=l: rowk.append(np.nan); rowq.append(np.nan); continue
            Wo_s=parts(lp,jp)[3]
            rowk.append(np.linalg.norm(Wk@Wo_s)/ (np.linalg.norm(Wk)*np.linalg.norm(Wo_s)/np.sqrt(384/64)))
            rowq.append(np.linalg.norm(Wq@Wo_s)/ (np.linalg.norm(Wq)*np.linalg.norm(Wo_s)/np.sqrt(384/64)))
        print(f"L{l}H{h} K:", " ".join("  -- " if np.isnan(x) else f"{x:5.2f}" for x in rowk))
        print(f"L{l}H{h} Q:", " ".join("  -- " if np.isnan(x) else f"{x:5.2f}" for x in rowq))
```
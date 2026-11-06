```python
import numpy as np
hd=64
def mats(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
def score(Z):
    s=np.linalg.svd(Z,compute_uv=False)
    return np.trace(Z)/s.sum()
OV={}
QKm={}
for l in range(4):
    for j in range(6):
        q,k,v,o=mats(l,j); OV[(l,j)]=o@v; QKm[(l,j)]=q.T@k/8
print("Induction-like score tr(QK_X @ OV_w)/nuc for writers (rows) -> readers X (cols)")
writers=[(l,j) for l in range(3) for j in range(6)]
readers=[(l,j) for l in range(1,4) for j in range(6)]
hdr="        "+" ".join("L%dH%d"%r for r in readers)
print(hdr)
for w in writers:
    row=[]
    for r in readers:
        if r[0]<=w[0]: row.append("  .  "); continue
        Z=QKm[r]@OV[w]
        row.append("%5.2f"%score(Z))
    print("L%dH%d  "%w," ".join(row))
print("direct (distance 0) tr(QK)/nuc:", {r:round(score(QKm[r]),2) for r in readers})
```
```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
M=[]
for j in [1,2,4,5]:
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v); M.append(vt[:2]*s[:2,None])
u,s,vt=np.linalg.svd(np.vstack(M)); A=vt[:2]
q,k,v,o=H(0,3); QK=q.T@k
ev,evec=np.linalg.eig(QK)
idx=np.argsort(-np.abs(ev))
seen=0
for i in idx[:40]:
    if ev[i].imag< -1e-9: continue
    vec=evec[:,i]
    # plane spanned by real and imag parts
    P=np.linalg.qr(np.stack([vec.real,vec.imag],1))[0] if abs(ev[i].imag)>1e-9 else vec.real[:,None]/np.linalg.norm(vec.real)
    ov=np.linalg.svd(A@P,compute_uv=False)
    print(f"{abs(ev[i]):.2f}@{np.degrees(np.angle(ev[i])):.0f}  overlap with A: {ov.round(2)}")
# also the 2x2 restriction of each head's QK and OV to A
for j in range(6):
    q,k,v,o=H(0,j)
    print(j, "A QK A^T:\n", (A@q.T@k@A.T).round(3), " |QK|", np.linalg.norm(q.T@k).round(2))
```
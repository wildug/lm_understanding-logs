```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
q3,k3,v3,o3=H(0,3); OV3=o3@v3
T=np.linalg.svd(OV3)[2][:18].T
def st(M):
    ev=np.linalg.eigvals(M); return f"{ev.real.sum()/np.abs(ev).sum():+.2f}/{np.trace(M)/np.linalg.norm(M):+.2f}"
srcs=[(0,j) for j in range(6)]+[(1,j) for j in range(6)]+[(2,j) for j in range(6)]
print("induction-type score T^T QK OV_src T  (eig-pos-frac / trace/fro), for each later head and source head")
for l in range(1,4):
    for j in range(6):
        q,k,v,o=H(l,j); QK=q.T@k
        row=[]
        for (ls,js) in srcs:
            if ls>=l: continue
            qs,ks,vs,os_=H(ls,js); M=T.T@QK@(os_@vs)@T
            row.append(st(M))
        print(f"L{l}H{j}:", " ".join(row))
```
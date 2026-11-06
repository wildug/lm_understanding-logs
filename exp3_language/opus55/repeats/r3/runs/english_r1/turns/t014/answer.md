```python
import numpy as np
np.set_printoptions(linewidth=200)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
U,S,Vt=np.linalg.svd(W['W_proj.3'])
L=U[:,1:28]
Q,K,V,O=hh(0,2); u,s,vt=np.linalg.svd(O@V); T=vt[:30].T
for j in range(6):
    Q,K,V,O=hh(3,j); OV=O@V
    print(f'L3H{j} sv of L^T OV (all inputs):',np.round(np.linalg.svd(L.T@OV,compute_uv=False)[:30],2))
    print(f'      sv of L^T OV T:',np.round(np.linalg.svd(L.T@OV@T,compute_uv=False)[:30],2))
    print(f'      energy frac of OV output in L: {np.linalg.norm(L.T@OV)**2/np.linalg.norm(OV)**2:.2f} (rand {27/384:.2f})')
```
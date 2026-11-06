```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def topout(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return U[:,:k]
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
P=topin(np.vstack([hm[(0,1)][0],hm[(0,1)][1],hm[(0,5)][0],hm[(0,5)][1]]),16)
E=topin(np.hstack([topin(hm[(0,1)][3]@hm[(0,1)][2],20),topin(hm[(0,5)][3]@hm[(0,5)][2],20)]).T,28)
M0=topout(W['W_proj.0'],60)
print('W_proj.0 sv', np.linalg.svd(W['W_proj.0'],compute_uv=False)[:70].round(1))
def frac_in(M,B): return float(np.linalg.norm(M@B)**2/np.linalg.norm(M)**2)
for l in range(1,4):
    for g in range(6):
        q,k,v,o=hm[(l,g)]
        print(f'L{l}H{g} q: E={frac_in(q,E):.2f} P={frac_in(q,P):.2f} M0={frac_in(q,M0):.2f} | k: E={frac_in(k,E):.2f} P={frac_in(k,P):.2f} M0={frac_in(k,M0):.2f} | v: E={frac_in(v,E):.2f} M0={frac_in(v,M0):.2f}')
```
```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def frac_in(M,B):  # fraction of row-norm^2 of M (reading side) inside subspace B (orthonormal cols)
    return float(np.linalg.norm(M@B)**2/np.linalg.norm(M)**2)
q1,k1,v1,o1=headmats(0,1); q5,k5,v5,o5=headmats(0,5)
P=np.linalg.qr(np.hstack([topin(q1,10),topin(k1,10),topin(q5,10),topin(k5,10)]))[0]
P=topin(np.hstack([topin(q1,10),topin(k1,10),topin(q5,10),topin(k5,10)]).T,16)
E=topin(np.hstack([topin(o1@v1,20),topin(o5@v5,20)]).T,28)
print('P,E overlap', np.linalg.svd(P.T@E,compute_uv=False).round(2))
q4,k4,v4,o4=headmats(0,4); q0,k0,v0,o0=headmats(0,0)
for name,M in [('OV4',o4@v4),('OV0',o0@v0),('OV2',headmats(0,2)[3]@headmats(0,2)[2]),('OV3',headmats(0,3)[3]@headmats(0,3)[2]),('q2',headmats(0,2)[0]),('k2',headmats(0,2)[1]),('q3',headmats(0,3)[0]),('k3',headmats(0,3)[1]),('q0',q0),('k0',k0)]:
    print(name,'in P',round(frac_in(M,P),2),'in E',round(frac_in(M,E),2))
```
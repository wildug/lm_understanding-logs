```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
P=W['W_proj.3']; O=W['W_o.3']
rn=np.linalg.norm(P,axis=1); ro=np.linalg.norm(O,axis=1)
bad=set(np.argsort(-rn)[:6])|set(np.argsort(-ro)[:6])
keep=np.array([i for i in range(384) if i not in bad])
Uk,sk,_=np.linalg.svd(P[keep])
def full(u):
    v=np.zeros(384); v[keep]=u; return v
w0=W['ln1_w.0']
A=np.vstack([W['W_q.0']*w0,W['W_k.0']*w0,W['W_v.0']*w0,W['W_fc.0']*W['ln2_w.0']])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
for npin in [100,150]:
    Pin=vA[:npin].T
    for sel in [list(range(24)), list(range(24))+[26], list(range(27)), list(range(40))]:
        L=np.stack([full(Uk[:,k]) for k in sel],1)
        M=L.T@OVl(3,3)@Pin
        print(npin, len(sel), np.linalg.svd(M,compute_uv=False)[:30])
# per clean direction, L3H3 write share (excluding outlier coords)
OV=OVl(3,3)[keep]
print('share per dir', np.array([np.linalg.norm(Uk[:,k]@OV)/np.linalg.norm(OV) for k in range(34)]))
```
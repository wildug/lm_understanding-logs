```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]
    return [(Q[64*j:64*j+64],K[64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']; B=np.where(lw0<0.3)[0]
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw0) for j in [0,1,4,5])
U,S,Vt=np.linalg.svd(OVu); U3=U[:,:3]
Rm=np.eye(384)-U3@U3.T
dirs={}
for l in [1,2,3]:
    for h in range(6):
        Q,K=HS[l][h]
        M=Q.T@K@Rm   # remove sink on key side
        u,s,vt=np.linalg.svd(M)
        dirs[(l,h)]=(vt[0],u[:,0])
        print(f'L{l}H{h} QK sv (key-side sink removed)',np.round(s[:8],2))
keys=list(dirs)
print('key-side top-dir cosines')
print(np.round(np.abs(np.array([[dirs[a][0]@dirs[b][0] for b in keys] for a in keys])),2))
```
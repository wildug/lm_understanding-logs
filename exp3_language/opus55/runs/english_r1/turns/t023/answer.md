```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
B=np.where(lw0<0.3)[0]; TB=np.eye(384)[:,B]
for l in [1,2,3]:
    for h in range(6):
        Q,K,V,O=HS[l][h]
        Md=TB.T@Q.T@K@TB
        sym=(Md+Md.T)/2
        e=np.linalg.eigvalsh(sym)
        print(f'L{l}H{h} sym eig most neg',np.round(e[:6],2),'most pos',np.round(e[-6:][::-1],2))
```
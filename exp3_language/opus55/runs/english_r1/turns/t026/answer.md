```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']; B=np.where(lw0<0.3)[0]; TB=np.eye(384)[:,B]
_,_,V2,O2=HS[0][2]
for (l,h) in [(3,1),(3,0),(3,2),(1,2),(1,3)]:
    Q,K,V,O=HS[l][h]
    M=TB.T@Q.T@K@O2@V2@TB
    ev=np.linalg.eigvals(M); ev=ev[np.argsort(-np.abs(ev))]
    print(f'L{l}H{h}',' '.join(f'{x.real:+.2f}{x.imag:+.2f}j' for x in ev[:25]))
    s=np.linalg.svd(M,compute_uv=False); print('   sv',np.round(s[:25],2))
```
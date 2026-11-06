```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
def match(M):
    ev=np.linalg.eigvals(M); return np.real(ev).sum()/np.abs(ev).sum()
_,_,V2,O2=HS[0][2]
OV2=O2@V2
lw0=W['ln1_w.0']; B=np.where(lw0<0.3)[0]; TB=np.eye(384)[:,B]
for l in [1,2,3]:
    for h in range(6):
        Q,K,V,O=HS[l][h]
        MB=(OV2).T@Q.T@K   # x_i(through L0H2 on query side) vs key residual direct
        MB_T=MB@TB; MB_T=TB.T@MB_T if False else None
        # restrict input of OV2 (layer0 input) to B coords and key side to B coords
        M1=TB.T@OV2.T@Q.T@K@TB
        M2=TB.T@Q.T@K@OV2@TB
        r1=np.linalg.norm(M1)/(np.linalg.norm(TB.T@Q.T@K@TB)*np.linalg.norm(OV2@TB)/384**0.5)
        r2=np.linalg.norm(M2)/(np.linalg.norm(TB.T@Q.T@K@TB)*np.linalg.norm(OV2@TB)/384**0.5)
        print(f'L{l}H{h} formB(q via L0H2, k direct) match {match(M1):+.2f} ratio {r1:.2f} | formA(q direct,k via L0H2) {match(M2):+.2f} ratio {r2:.2f}')
```
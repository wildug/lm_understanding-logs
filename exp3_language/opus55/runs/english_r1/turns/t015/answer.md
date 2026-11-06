```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
lw0=W['ln1_w.0']
B=np.where(lw0<0.3)[0]; A=np.where(lw0>=0.3)[0]
print(len(A),len(B))
TB=np.eye(384)[:,B]
def match(M):
    ev=np.linalg.eigvals(M); return np.real(ev).sum()/np.abs(ev).sum()
_,_,V2,O2=HS[0][2]
for l in [1,2,3]:
    for h in range(6):
        Q,K,V,O=HS[l][h]
        Mind=TB.T@Q.T@K@O2@V2@TB   # query input token-dims, key: L0H2 output from token dims
        Mdir=TB.T@Q.T@K@TB          # same-token matching direct
        # random baseline: replace O2 by other L0 head with same norm? use random rotation
        print(f'L{l}H{h} induction-match {match(Mind):+.2f} norm {np.linalg.norm(Mind):.2f} | direct token match {match(Mdir):+.2f} norm {np.linalg.norm(Mdir):.2f} | full M {np.linalg.norm(Q.T@K):.1f}')
```
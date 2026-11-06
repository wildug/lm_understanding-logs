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
rng=np.random.default_rng(0)
for (l2,h2) in [(3,h) for h in range(6)]+[(2,h) for h in range(6)]:
    Q,K,V,O=HS[l2][h2]
    out=[]
    for l1 in range(l2):
        for h1 in range(6):
            _,_,V1,O1=HS[l1][h1]
            M=Q.T@K@O1@V1
            # baseline: random orthogonal rotation of O1's output space
            out.append(f'{l1}{h1}:{match(M):+.2f}/{np.linalg.norm(M)/ (np.linalg.norm(Q.T@K)*np.linalg.norm(O1@V1)/384**0.5):.1f}')
    print(f'L{l2}H{h2}',' '.join(out))
```
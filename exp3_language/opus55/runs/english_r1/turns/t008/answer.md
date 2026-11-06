```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
C=np.eye(384)-np.ones((384,384))/384
def match(M):
    ev=np.linalg.eigvals(M); return np.real(ev).sum()/np.abs(ev).sum()
# QK circuit through L0 head h1 on key side: x_i^T Q2^T K2 O1 V1 x_j
for l2 in [1,2,3]:
    print('reader layer',l2)
    for h2 in range(6):
        Q2,K2,_,_=HS[l2][h2]
        row=[]
        for h1 in range(6):
            _,_,V1,O1=HS[0][h1]
            M=Q2.T@K2@C@O1@V1   # 384x384
            # compare: query side reads same input (direct path) -> matching score
            row.append(f'{match(M):+.2f}/{np.linalg.norm(M):.1f}')
        print(' h2',h2,row)
```
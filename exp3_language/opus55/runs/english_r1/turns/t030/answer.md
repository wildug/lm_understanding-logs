```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
Q2,K2,V2,O2=HS[0][2]
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2])); P=vt[:24].T
OV2=O2@V2
print('|OV2 P| (pos moved by L0H2)',np.linalg.norm(OV2@P),' |OV2|',np.linalg.norm(OV2))
for l in [1,2,3]:
    for h in range(6):
        Q,K,V,O=HS[l][h]; M=Q.T@K
        a=np.linalg.norm(P.T@M@P)
        b=np.linalg.norm(P.T@OV2.T@M@P)   # q gets pos via L0H2, k direct pos
        c=np.linalg.norm(P.T@M@OV2@P)     # q direct pos, k via L0H2
        d=np.linalg.norm(P.T@OV2.T@M@OV2@P)
        print(f'L{l}H{h} PP={a:.2f} (L0H2 q)P={b:.2f} P(L0H2 k)={c:.2f} both={d:.2f} |M|={np.linalg.norm(M):.1f}')
```
```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
Q2,K2,V2,O2=HS[0][2]
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2]))
P=vt[:20].T
Pp=P@P.T; R=np.eye(384)-Pp
for l in range(4):
    for j in range(6):
        Q,K,V,O=HS[l][j]
        M=Q.T@K
        a=np.linalg.norm(P.T@M@P); b=np.linalg.norm(M)
        ev=np.linalg.eigvals(P.T@M@P); ev=ev[np.argsort(-np.abs(ev))]
        print(f'L{l}H{j} |M|={b:.1f} |PMP|={a:.2f} frac={a/b:.2f} |q in P|={np.linalg.norm(Q@P)/np.linalg.norm(Q):.2f} |k in P|={np.linalg.norm(K@P)/np.linalg.norm(K):.2f}',
              'eigP',' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in ev[:6]))
```
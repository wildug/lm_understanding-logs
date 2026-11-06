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
print('QK2 stacked sv',np.round(s[:30],2))
P=vt[:20].T
M=Q2.T@K2
Mp=P.T@M@P
ev=np.linalg.eigvals(Mp); ev=ev[np.argsort(-np.abs(ev))]
print('L0H2 QK in P eig:',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev))
print('fraction of |M| in PxP',np.linalg.norm(Mp)/np.linalg.norm(M))
# raw (unfolded) coords: which residual dims are in P
w=W['ln1_w.0']
pw=(P**2).sum(1)
idx=np.argsort(-pw)[:40]; print('dims most in P',idx); print('their ln1_w.0',np.round(w[idx],2))
print('corr of ln1_w.0 with P weight',np.corrcoef(w,pw)[0,1])
```
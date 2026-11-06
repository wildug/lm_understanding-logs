```python
import numpy as np
np.set_printoptions(linewidth=200)
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]; V=W[f'W_v.{l}']*lw[None,:]
    O=W[f'W_o.{l}']
    return [(Q[64*j:64*j+64],K[64*j:64*j+64],V[64*j:64*j+64],O[:,64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
for l in range(4):
    for j in range(6):
        Q,K,V,O=HS[l][j]
        M=Q.T@K
        Ssym=(M+M.T)/2; A=(M-M.T)/2
        ev=np.linalg.eigvals(K@Q.T)
        ev=ev[np.argsort(-np.abs(ev))]
        evs=np.linalg.eigvalsh(Ssym)
        ov=np.linalg.eigvals(V@O)  # nonzero eigs of O V
        print(f'L{l}H{j} |M|={np.linalg.norm(M):.1f} asym/sym={np.linalg.norm(A)/np.linalg.norm(Ssym):.2f} sym+/-={evs[evs>0].sum()/-evs[evs<0].sum():.2f}',
              'QKeig', ' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in ev[:5]),
              '| OV Re-sum/abs-sum',round(float(np.real(ov.sum())/np.abs(ov).sum()),2), '|OV|',round(float(np.linalg.norm(O@V)),2))
```
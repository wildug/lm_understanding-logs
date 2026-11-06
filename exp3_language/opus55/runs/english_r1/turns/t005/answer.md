```python
import numpy as np
np.set_printoptions(linewidth=200)
for l in range(4):
    for j in range(6):
        Q,K,V,O=HS[l][j]
        M=Q.T@K  # bilinear: x_i^T M x_j
        Ssym=(M+M.T)/2; A=(M-M.T)/2
        ev=np.linalg.eigvals(K@Q.T)
        ev=ev[np.argsort(-np.abs(ev))]
        top=ev[:6]
        evs=np.linalg.eigvalsh(Ssym)
        print(f'L{l}H{j} |M|={np.linalg.norm(M):.1f} asym/sym={np.linalg.norm(A)/np.linalg.norm(Ssym):.2f} sym eig +sum/-sum={evs[evs>0].sum()/-evs[evs<0].sum():.2f}',
              'top eig', ' '.join(f'{abs(e):.1f}@{np.degrees(np.angle(e)):.0f}' for e in top),
              ' trace ratio',round(float(np.real(ev.sum())/np.abs(ev).sum()),2))
```
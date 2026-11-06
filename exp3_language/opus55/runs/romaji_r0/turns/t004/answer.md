```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for l in range(2):
    w=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}']*w[None,:]; Wk=W[f'W_k.{l}']*w[None,:]
    for j in range(6):
        s=slice(64*j,64*j+64)
        # eigenvalues of QK restricted: use 64x64 form Wk Wq^T (same nonzero eigs as Wq^T Wk)
        M=Wk[s]@Wq[s].T
        ev=np.linalg.eigvals(M)
        idx=np.argsort(-np.abs(ev))[:12]
        print(f'L{l}H{j}', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]))
```
```python
import numpy as np
for l in range(4):
    lw=W[f'ln1_w.{l}']; lb=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(64*j,64*j+64)
        Qr=W[f'W_q.{l}'][s]; Kr=W[f'W_k.{l}'][s]; Vr=W[f'W_v.{l}'][s]
        Q=Qr*lw; K=Kr*lw
        qb=Qr@lb; kb=Kr@lb
        print(f'L{l}H{j} |Qraw|={np.linalg.norm(Qr):.2f} |Q|={np.linalg.norm(Q):.2f} |K|={np.linalg.norm(K):.2f} |V|={np.linalg.norm(Vr*lw):.2f} |qb|={np.linalg.norm(qb):.2f} |kb|={np.linalg.norm(kb):.2f} |qb^T K|={np.linalg.norm(qb@K):.2f} |Q^T kb|={np.linalg.norm(Q.T@kb):.2f}')
```
```python
import numpy as np
w=W['ln1_w.0']; b=W['ln1_b.0']
for l in range(4):
  w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
  for h in range(6):
    s=slice(64*h,64*h+64)
    Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
    ev=np.linalg.eigvals(K@Q.T)  # eigenvalues of Q^T K nonzero
    idx=np.argsort(-np.abs(ev))[:10]
    e=ev[idx]
    qb=W[f'W_q.{l}'][s]@b
    kpref=K.T@qb/8
    print(l,h,' '.join(f'{abs(x):.2f}@{np.degrees(np.angle(x)):.0f}' for x in e), ' |kpref|*19.6=%.2f'%(np.linalg.norm(kpref)*19.6), ' sum Re/sum|ev|=%.2f'%(ev.real.sum()/np.abs(ev).sum()))
```
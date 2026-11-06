```python
import numpy as np
hd=64
def H(l,j):
    lw=W[f'ln1_w.{l}'];lb=W[f'ln1_b.{l}'];s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s], W[f'W_q.{l}'][s]@lb, W[f'W_k.{l}'][s]@lb, W[f'W_v.{l}'][s]@lb
for l in range(4):
  for j in range(6):
    Q,K,V,O,qb,kb,vb=H(l,j)
    QK=Q.T@K
    ev=np.linalg.eigvals(QK); idx=np.argsort(-np.abs(ev))[:8]
    keybias=K.T@qb   # query-independent preference over keys (direction in xhat space)
    print(f'L{l}H{j} eig', ' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[idx]), '| keybias norm %.2f'%np.linalg.norm(keybias), '| |QK| %.2f'%np.linalg.norm(QK))
```
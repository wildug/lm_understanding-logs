```python
import numpy as np
hd=64
w=W['ln1_w.0']
for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    Wq=W['W_q.0'][s]*w; Wk=W['W_k.0'][s]*w
    # eigenvalues of QK = Wq^T Wk equal nonzero eigs of Wk Wq^T (64x64)
    ev=np.linalg.eigvals(Wk@Wq.T)
    ev=ev[np.argsort(-np.abs(ev))]
    print(f'L0H{j}', ' '.join(f'{abs(e):.2f}<{np.degrees(np.angle(e)):.0f}' for e in ev[:16]))
```
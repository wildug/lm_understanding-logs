```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w = W['ln1_w.0']
for (l,j) in [(0,2),(0,3),(1,0),(1,1)]:
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    Wq = W[f'W_q.{l}'][s]*w[None,:]; Wk = W[f'W_k.{l}'][s]*w[None,:]
    # eigenvalues of M = Wq^T Wk restricted: nonzero eigs equal eigs of Wk Wq^T (64x64)
    ev = np.linalg.eigvals(Wk @ Wq.T)/8
    idx = np.argsort(-np.abs(ev))
    ev = ev[idx]
    print(f'L{l}H{j} top eig |.|', np.abs(ev[:24]).round(2))
    print('   angle deg', (np.angle(ev[:24])*180/np.pi).round(0))
    S = (Wq.T@Wk + Wk.T@Wq)/2/8; A=(Wq.T@Wk - Wk.T@Wq)/2/8
    print('   ||sym|| %.2f ||antisym|| %.2f  trace %.2f' % (np.linalg.norm(S), np.linalg.norm(A), np.trace(Wq.T@Wk)/8))
```
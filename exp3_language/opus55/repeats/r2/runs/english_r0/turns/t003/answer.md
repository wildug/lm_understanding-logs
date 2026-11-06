```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for l in range(4):
    w = W[f'ln1_w.{l}']
    for j in range(6):
        s = slice(64*j, 64*j+64)
        Wq = W[f'W_q.{l}'][s]*w[None,:]; Wk = W[f'W_k.{l}'][s]*w[None,:]; Wv = W[f'W_v.{l}'][s]*w[None,:]
        OV = W[f'W_o.{l}'][:, s] @ Wv
        QK = Wq.T @ Wk / 8
        sov = np.linalg.svd(OV, compute_uv=False); sqk = np.linalg.svd(QK, compute_uv=False)
        print(f'L{l}H{j} OV sv', sov[:8], ' QK sv', sqk[:8], 'normsQ %.1f K %.1f V %.1f O %.1f'%(np.linalg.norm(Wq),np.linalg.norm(Wk),np.linalg.norm(Wv),np.linalg.norm(W[f'W_o.{l}'][:, s])))
```
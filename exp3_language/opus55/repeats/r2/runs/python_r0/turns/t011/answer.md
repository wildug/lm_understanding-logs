```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
for j in range(6):
    s=np.linalg.svd(W['W_v.0'][S(j)],compute_uv=False)
    so=np.linalg.svd(W['W_o.0'][:,S(j)],compute_uv=False)
    sq=np.linalg.svd(W['W_q.0'][S(j)],compute_uv=False)
    sk=np.linalg.svd(W['W_k.0'][S(j)],compute_uv=False)
    print(f'L0H{j} Wv sv', s.round(2)); print('      Wo sv', so.round(2)); print('      Wq sv',sq.round(2)); print('      Wk sv',sk.round(2))
```
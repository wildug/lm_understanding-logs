```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for nm in ['W_proj.3','W_o.3','W_fc.0','W_q.0','W_k.0','W_v.0','W_o.0','W_proj.0']:
    s = np.linalg.svd(W[nm], compute_uv=False)
    print(nm, s[:80])
# combined input space of layer 0
M = np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0'],W['W_fc.0']*0.3],0)
s = np.linalg.svd(M, compute_uv=False); print('L0 input combined', s[:90])
```
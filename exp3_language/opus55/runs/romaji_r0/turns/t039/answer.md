```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w0=W['ln1_w.0']
for j in range(6):
    s=slice(64*j,64*j+64)
    for nm in ['W_v.0','W_q.0','W_k.0']:
        sv=np.linalg.svd(W[nm][s]*w0,compute_uv=False)
        print(f'{nm} H{j}', sv[:40])
```
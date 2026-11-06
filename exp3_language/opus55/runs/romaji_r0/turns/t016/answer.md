```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for nm in ['W_proj.3','W_o.3','W_proj.2','W_o.2','W_proj.1','W_proj.0']:
    s=np.linalg.svd(W[nm],compute_uv=False)
    print(nm, s[:60])
B=np.hstack([W['W_proj.3'],W['W_o.3']])
s=np.linalg.svd(B,compute_uv=False); print('stack L3 out', s[:60])
```
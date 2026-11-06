```python
import numpy as np
np.set_printoptions(linewidth=200, precision=2, suppress=True)
for nm in ['W_proj.3','W_o.3','W_proj.2','W_o.2','W_proj.1','W_proj.0']:
    s=np.linalg.svd(W[nm],compute_uv=False)
    print(nm, s[:45])
    print('   ratios', (s[1:45]/s[:44]))
```
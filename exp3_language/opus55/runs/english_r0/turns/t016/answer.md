```python
import numpy as np
for nm in ['W_proj.3','W_o.3','W_proj.2','W_fc.3','W_v.3']:
    sv=np.linalg.svd(W[nm],compute_uv=False)
    print(nm,np.round(sv[:60],2))
    print('   ratios',np.round(sv[1:60]/sv[:59],3))
```
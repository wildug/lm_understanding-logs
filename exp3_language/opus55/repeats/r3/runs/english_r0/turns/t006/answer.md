```python
import numpy as np
def sv(M): return np.linalg.svd(M,compute_uv=False)
for nm in ['W_proj.3','W_o.3','W_proj.2','W_o.2','W_proj.1','W_proj.0']:
    s=sv(W[nm]); print(nm, np.round(s[:60],2)); print('   ...', np.round(s[60:200:10],2))
# ratio of consecutive sv for W_proj.3 to find knee
s=sv(W['W_proj.3']); print('ratios proj3', np.round(s[1:45]/s[:44],3))
# output side of layer3 OV per head (column space of W_o restricted)
for j in range(6):
    sl=slice(64*j,64*j+64); print('L3H',j,'W_o cols sv',np.round(sv(W['W_o.3'][:,sl])[:40],2))
```
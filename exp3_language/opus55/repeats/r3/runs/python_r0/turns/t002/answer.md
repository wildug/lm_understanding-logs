```python
import numpy as np
l=0
M = np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0'],W['W_fc.0']],0)
s = np.linalg.svd(M, compute_uv=False)
print(np.round(s[:80],2))
print(np.round(s[80:200:5],2))
for nm in ['W_q.0','W_k.0','W_v.0','W_fc.0','W_q.1','W_k.1','W_v.1','W_fc.1','W_q.3','W_fc.3']:
    s=np.linalg.svd(W[nm],compute_uv=False)
    print(nm, np.round(s[:40],2), np.round(s[[60,100,150,200,300,383]],3))
```
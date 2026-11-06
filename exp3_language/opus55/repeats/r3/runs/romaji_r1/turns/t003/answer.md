```python
import numpy as np
for name in ['W_q.0','W_k.0','W_v.0','W_fc.0']:
    s=np.linalg.svd(W[name],compute_uv=False)
    print(name, np.round(s[:60],2))
    print('   ...', np.round(s[60:200:10],3))
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s=np.linalg.svd(A,compute_uv=False)
print('stack', np.round(s[:80],2)); print(np.round(s[80:384:16],3))
```
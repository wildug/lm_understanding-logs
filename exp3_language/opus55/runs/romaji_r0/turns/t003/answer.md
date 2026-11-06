```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w=W['ln1_w.0']
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])*w[None,:]
s=np.linalg.svd(A,compute_uv=False)
print('stack qkv0 folded sv', s[:200])
A2=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s2=np.linalg.svd(A2,compute_uv=False)
print('stack qkv0 unfolded sv', s2[:200])
print('ln1_w.0 sorted', np.sort(w)[::-1][:60], np.sort(w)[:40])
```
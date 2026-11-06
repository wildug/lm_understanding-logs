```python
import numpy as np
def sv(M): return np.linalg.svd(M,compute_uv=False)
w=W['ln1_w.0']
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
print('qkv0 raw', sv(A)[:80].round(2))
print('qkv0 scaled by ln1w', sv(A*w)[:80].round(2))
print('fc0', sv(W['W_fc.0'])[:80].round(2))
print('proj3', sv(W['W_proj.3'])[:80].round(2))
print('o3', sv(W['W_o.3'])[:80].round(2))
```
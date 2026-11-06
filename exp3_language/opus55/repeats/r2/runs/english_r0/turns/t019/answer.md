```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w0=W['ln1_w.0']
A = np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']],0)*w0[None,:]
s = np.linalg.svd(A, compute_uv=False)
print('stack qkv0 sv', s[:90])
# per-head value readers excluding broad heads: only L0H2 and L0H3
for j in range(6):
    sl=slice(64*j,64*j+64)
print('fc0 folded sv 0..100', np.linalg.svd(W['W_fc.0']*W['ln2_w.0'][None,:], compute_uv=False)[:100])
print('fc0 raw sv 0..100', np.linalg.svd(W['W_fc.0'], compute_uv=False)[:100])
```
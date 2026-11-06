```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
A=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']],0)
s=np.linalg.svd(A,compute_uv=False); print('stack qkv.0 unfolded sv:\n', s.round(2))
w=W['ln1_w.0']
s2=np.linalg.svd(A*w,compute_uv=False); print('stack qkv.0 folded sv:\n', s2[:80].round(2))
s3=np.linalg.svd(W['W_fc.0'],compute_uv=False); print('W_fc.0 sv:\n', s3.round(2))
print('ln2_w.0 sorted:', np.sort(W['ln2_w.0'])[::-1][:40].round(2), np.sort(W['ln2_w.0'])[:20].round(3))
```
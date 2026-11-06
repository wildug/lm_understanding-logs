```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
s=np.linalg.svd(A,compute_uv=False); print('stack Wv H1,H5 sv', s[:50].round(2))
print('ratios', (s[1:50]/s[:49]).round(2))
# random bulk reference: 128x384 gaussian std 0.02
r=np.linalg.svd(np.random.default_rng(0).standard_normal((128,384))*0.02,compute_uv=False); print('random top', r[:5].round(2))
# Also stack all L0 Wv
A2=W['W_v.0']; s2=np.linalg.svd(A2,compute_uv=False); print('all Wv.0 sv', s2[:60].round(2))
r2=np.linalg.svd(np.random.default_rng(0).standard_normal((384,384))*0.02,compute_uv=False); print('random 384 top', r2[:5].round(2))
# Wo of H1,H5 (write side) 
B=np.concatenate([W['W_o.0'][:,S(1)],W['W_o.0'][:,S(5)]],1)
sb=np.linalg.svd(B,compute_uv=False); print('stack Wo H1,H5 sv', sb[:60].round(2))
```
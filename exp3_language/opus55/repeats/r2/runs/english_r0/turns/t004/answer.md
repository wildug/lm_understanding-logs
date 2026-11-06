```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
rng = np.random.default_rng(0)
w = W['ln1_w.0']
for j in [2,3,0]:
    s = slice(64*j, 64*j+64)
    Wv = W['W_v.0'][s]*w[None,:]
    Wo = W['W_o.0'][:, s]
    OV = Wo @ Wv
    print(f'L0H{j} OV sv all 64:', np.linalg.svd(OV, compute_uv=False)[:64])
    print('  Wv sv:', np.linalg.svd(Wv, compute_uv=False)[:64])
    print('  Wo sv:', np.linalg.svd(Wo, compute_uv=False)[:64])
    # random baseline: permute entries of Wv
    Wvr = rng.permutation(W['W_v.0'][s].ravel()).reshape(64,384)*w[None,:]
    print('  rand Wv sv:', np.linalg.svd(Wvr, compute_uv=False)[:10])
```
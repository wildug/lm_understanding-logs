```python
import numpy as np
hd=64
w1=W['ln1_w.0']
np.set_printoptions(linewidth=200, precision=2, suppress=True)
for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    for nm in ['q','k','v']:
        M=W[f'W_{nm}.0'][s]*w1
        sv=np.linalg.svd(M,compute_uv=False)
        print(f'L0H{j} W{nm}', sv[:34])
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*w1)
    print(f'L0H{j} OV', np.linalg.svd(OV,compute_uv=False)[:34])
```
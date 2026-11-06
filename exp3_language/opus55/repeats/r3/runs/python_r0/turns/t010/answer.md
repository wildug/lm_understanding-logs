```python
import numpy as np
hd=64
w1=W['ln1_w.0']
np.set_printoptions(linewidth=200, precision=3, suppress=True)
for j in [1,5,4,0]:
    s=slice(j*hd,(j+1)*hd)
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*w1)
    sv=np.linalg.svd(OV,compute_uv=False)[:64]
    print(f'L0H{j} OV', sv)
    print('  ratios', sv[1:40]/sv[:39])
```
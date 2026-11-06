```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
for j in range(6):
    q,k,v,o=headmats(0,j)
    print(f'L0H{j} OV', np.linalg.svd(o@v,compute_uv=False)[:40].round(2))
    print(f'L0H{j} V ', np.linalg.svd(v,compute_uv=False)[:40].round(2))
```
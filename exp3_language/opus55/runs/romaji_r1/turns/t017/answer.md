```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
for j in [3,0]:
    Wq,Wk,Wv,Wo=head(0,j)
    print(f"L0H{j} Wv sv:",np.linalg.svd(Wv,compute_uv=False))
    print(f"L0H{j} OV sv:",np.linalg.svd(Wo@Wv,compute_uv=False)[:50])
    print(f"L0H{j} Wq sv:",np.linalg.svd(Wq,compute_uv=False)[:50])
    print(f"L0H{j} Wk sv:",np.linalg.svd(Wk,compute_uv=False)[:50])
# raw (no gain) Wv
s=slice(3*64,4*64)
print("raw Wv L0H3 sv:",np.linalg.svd(W['W_v.0'][s],compute_uv=False))
```
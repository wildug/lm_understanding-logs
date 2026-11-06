```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
P3=W['W_proj.3']
s=np.linalg.svd(P3,compute_uv=False); print("W_proj.3 sv:",s[:45]); print("   ...",s[45:120:5])
O3=W['W_o.3']; s=np.linalg.svd(O3,compute_uv=False); print("W_o.3 sv:",s[:45])
# OV of layer-3 heads combined (with ln gain)
g=W['ln1_w.3']
OVs=[W['W_o.3'][:,j*hd:(j+1)*hd]@(W['W_v.3'][j*hd:(j+1)*hd]*g) for j in range(6)]
s=np.linalg.svd(np.hstack(OVs),compute_uv=False); print("stacked L3 OV sv:",s[:45])
for l in [0,1,2]:
    s=np.linalg.svd(W[f'W_proj.{l}'],compute_uv=False); print(f"W_proj.{l} sv:",s[:40])
```
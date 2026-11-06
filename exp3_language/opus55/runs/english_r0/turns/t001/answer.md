```python
import numpy as np
for k in sorted(W.keys()):
    a=W[k]
    print(k, a.shape, a.dtype, float(np.abs(a).mean()), float(a.std()), float(a.mean()))
for l in range(4):
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        s=np.linalg.svd(W[f'{nm}.{l}'],compute_uv=False)
        print(l,nm,np.round(s[:12],2), 'med',round(float(np.median(s)),3),'min',round(float(s[-1]),3))
```
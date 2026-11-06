```python
import numpy as np
w0=W['ln1_w.0']
for a in [0,3]:
    sa=slice(64*a,64*a+64)
    OV=W['W_o.0'][:,sa]@(W['W_v.0'][sa]*w0)
    print(a, np.round(np.linalg.svd(OV,compute_uv=False)[:45],2))
# random baseline
rng=np.random.default_rng(1)
Vr=rng.normal(0,0.02,(64,384))*w0; Or=rng.normal(0,0.00707,(384,64))
print('rand', np.round(np.linalg.svd(Or@Vr,compute_uv=False)[:5],3))
```
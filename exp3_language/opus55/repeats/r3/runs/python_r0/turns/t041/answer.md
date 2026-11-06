```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
Wp=W['W_proj.3'].copy()
r=np.linalg.norm(Wp,axis=1); out=np.argsort(-r)[:8]; print('outlier rows', out, np.round(r[out],1))
for nrm in [0,3,5,8]:
    M=Wp.copy(); M[out[:nrm]]=0
    s=np.linalg.svd(M,compute_uv=False)
    print(nrm, s[:40])
# same for W_o.3 copy heads combined with MLP: stack normalized
```
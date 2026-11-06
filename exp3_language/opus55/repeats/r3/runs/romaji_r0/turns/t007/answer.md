```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
lw=W['ln1_w.0']
X=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']])*lw
s=np.linalg.svd(X,compute_uv=False)
print("stacked qkv L0 (lw-scaled) sv:",s[:70])
print("tail",s[70::30])
Xr=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s2=np.linalg.svd(Xr,compute_uv=False)
print("raw sv:",s2[:50])
print("raw tail",s2[50::30])
print("lw sorted desc:",np.sort(lw)[::-1][:60])
print("count lw>0.5:",np.sum(lw>0.5)," >0.4:",np.sum(lw>0.4)," >0.3:",np.sum(lw>0.3))
```
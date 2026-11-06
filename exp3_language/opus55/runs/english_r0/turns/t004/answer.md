```python
import numpy as np
hd=64
w=W['ln1_w.0']
for h in range(6):
    s=slice(h*hd,(h+1)*hd)
    OV=W['W_o.0'][:,s]@(W['W_v.0'][s]*w)
    sv=np.linalg.svd(OV,compute_uv=False)
    print(h,np.round(sv[:40],2))
# also V alone with w
for h in range(6):
    s=slice(h*hd,(h+1)*hd)
    sv=np.linalg.svd(W['W_v.0'][s]*w,compute_uv=False)
    print('V',h,np.round(sv[:40],2))
```
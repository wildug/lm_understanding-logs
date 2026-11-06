```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
H=6;hd=64
s=slice(3*hd,4*hd); OV=W['W_o.3'][:,s]@(W['W_v.3'][s]*W['ln1_w.3'])
for k in [24,26,28,30,32,36,40,50,80,384]:
    print(k, np.linalg.svd(Up[:,:k].T@OV,compute_uv=False)[:34].round(2))
# Also: L3H3 W_o alone projected
Wo=W['W_o.3'][:,s]
for k in [28,30,32,40]:
    print('Wo only',k, np.linalg.svd(Up[:,:k].T@Wo,compute_uv=False)[:34].round(2))
print('Wo L3H3 raw', np.linalg.svd(Wo,compute_uv=False).round(2))
print('Wv L3H3 raw', np.linalg.svd(W['W_v.3'][s]*W['ln1_w.3'],compute_uv=False).round(2))
```
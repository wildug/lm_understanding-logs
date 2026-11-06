```python
import numpy as np
Up,sp,_=np.linalg.svd(W['W_proj.3'])
one=np.ones(384)/np.sqrt(384)
np.set_printoptions(linewidth=250,precision=2,suppress=True)
print('cos with ones per proj3 dir', np.round(Up[:,:36].T@one,2))
# also L3 attention outputs: W_o.3 col space top dir
Uo,so,_=np.linalg.svd(W['W_o.3'])
print('W_o.3 top dirs cos with ones', np.round(Uo[:,:6].T@one,2), np.round(so[:6],2))
# overlap of W_o.3 top-2 dirs with proj3 dims
print('W_o.3 top2 vs proj3 dirs:', np.round(np.abs(Uo[:,:2].T@Up[:,:30]),2))
```
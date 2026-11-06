```python
import numpy as np
lw0=W['ln1_w.0']
for j in range(6):
    O=W['W_o.0'][:,64*j:64*j+64]; V=W['W_v.0'][64*j:64*j+64]
    s=np.linalg.svd(O@V,compute_uv=False); sf=np.linalg.svd(O@(V*lw0),compute_uv=False)
    so=np.linalg.svd(O,compute_uv=False)
    print(j,'OV raw',np.round(s[:36],2)); print('  OV fold',np.round(sf[:36],2)); print('  O',np.round(so[:36],2))
```
```python
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
one=np.ones(384)/np.sqrt(384)
for i in [0,1,2,27,28,29,30]:
    u=Up[:,i]
    idx=np.argsort(-abs(u))[:8]
    print(i, f'sv={Sp[i]:.2f} cos(ones)={u@one:.3f}  top coords', idx, np.round(u[idx],2), ' max|u|=%.2f'%abs(u).max())
# Coordinate concentration of the residual: which coords have huge weight in various writers
for nm in ['W_proj.0','W_proj.1','W_proj.2','W_proj.3','W_o.0','W_o.1','W_o.2','W_o.3']:
    r=np.linalg.norm(W[nm],axis=1)
    o=np.argsort(-r)[:6]
    print(nm, 'row norms top', o, np.round(r[o],2), 'median %.2f'%np.median(r))
```
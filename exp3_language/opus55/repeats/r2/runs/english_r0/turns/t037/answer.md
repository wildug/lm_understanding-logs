```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
U,s,Vt = np.linalg.svd(W['W_proj.3'], full_matrices=False)
special=[222,78,360,72,103,254,25,197,273,136,307,302]
ones = np.ones(384)/np.sqrt(384)
for i in range(34):
    u=U[:,i]
    top=np.argsort(-np.abs(u))[:4]
    print(i, '%.2f'%s[i], 'special-mass %.2f'%np.linalg.norm(u[special])**2, 'ones %.2f'%(u@ones), 'maxcoord', [(int(t),round(float(u[t]),2)) for t in top], 'kurt %.1f'%((u**4).sum()*384))
```
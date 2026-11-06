```python
import numpy as np
np.set_printoptions(linewidth=220)
for nm in ['W_proj.3','W_o.3','W_proj.2','W_o.2','W_proj.1','W_proj.0']:
    s=np.linalg.svd(W[nm],compute_uv=False)
    print(nm,np.round(s[:60],1))
C=np.hstack([W['W_proj.3'],W['W_o.3']])
s=np.linalg.svd(C,compute_uv=False); print('proj3+o3',np.round(s[:60],1))
print('ratios s_k/s_k+1 for proj3+o3:',np.round(s[:45]/s[1:46],2))
F=W['W_fc.3']*W['ln2_w.3']
print('W_fc.3 in sv',np.round(np.linalg.svd(F,compute_uv=False)[:60],1))
```
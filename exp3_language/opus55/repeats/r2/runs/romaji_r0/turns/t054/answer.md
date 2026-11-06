```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from scipy.stats import kurtosis
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
OVs=[hp(3,j)[3]@hp(3,j)[2] for j in range(6)]
for name,M in [('proj3',W['W_proj.3']),('proj3+OV3all',np.hstack([W['W_proj.3']]+[o for o in OVs])),('OV L3 all',np.hstack(OVs)),('proj2',W['W_proj.2'])]:
    U,S,_=np.linalg.svd(M,full_matrices=False)
    pr=np.array([1/np.sum(U[:,i]**4) for i in range(34)])
    gen=pr>80
    print(name,'sv',S[:34].round(1))
    print('    PR',pr.astype(int))
    print('    generic count among top 34:',gen.sum(), ' indices of non-generic:',np.where(~gen)[0])
```
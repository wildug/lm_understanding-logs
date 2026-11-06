```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from scipy.stats import kurtosis
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
OV3=hp(3,3)[3]@hp(3,3)[2]
for kR in [28,30,40]:
    R=Uo[:,:kR]
    Uc,Sc,Vc=np.linalg.svd(R.T@OV3,full_matrices=False)
    dirs=R@Uc
    pr=[1/np.sum(dirs[:,i]**4) for i in range(27)]
    ku=[kurtosis(dirs[:,i]) for i in range(27)]
    print('R',kR,'copy sv',Sc[:27].round(2))
    print('    PR',np.round(pr).astype(int))
    print('    kurt',np.round(ku,1))
print('proj3 raw dirs PR', [int(1/np.sum(Uo[:,i]**4)) for i in range(28)])
print('proj3 raw sv', So[:28].round(1))
```
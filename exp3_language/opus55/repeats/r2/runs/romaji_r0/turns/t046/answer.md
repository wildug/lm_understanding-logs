```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
from scipy.stats import kurtosis
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
OV3=hp(3,3)[3]@hp(3,3)[2]
for ns in [10,40]:
    S=np.argsort(-score)[:ns]; keep=np.setdiff1d(np.arange(384),S)
    A=W['W_proj.3'][keep]; B=OV3[keep]
    Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
    for kR in [30,40,60]:
        R=Ua[:,:kR]
        Uc,Sc,_=np.linalg.svd(R.T@B,full_matrices=False)
        C=R@Uc[:,:23]
        Ar=A-C@(C.T@A)
        Ur,Sr,_=np.linalg.svd(Ar,full_matrices=False)
        pr=[1/np.sum(Ur[:,i]**4) for i in range(12)]
        ku=[kurtosis(Ur[:,i]) for i in range(12)]
        print(f'ns{ns} R{kR} residual sv',Sr[:12].round(1))
        print('      PR',np.round(pr).astype(int),' kurt',np.round(ku,1))
```
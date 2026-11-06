```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
U,s,_=np.linalg.svd(W['W_proj.3'])
ks=[10,15,20,21,22,23,24,25,26,27,28,29,30,32,36,40,50]
print('k:',ks)
for l in [3,2]:
    for j in range(6):
        O=W[f'W_o.{l}'][:,64*j:64*j+64]
        OV=OVl(l,j)
        fr=[np.linalg.norm(U[:,:k].T@OV)**2/np.linalg.norm(OV)**2 for k in ks]
        print(f'L{l}H{j} OV frac', np.array(fr))
for l in [2,1,0]:
    P=W[f'W_proj.{l}']
    fr=[np.linalg.norm(U[:,:k].T@P)**2/np.linalg.norm(P)**2 for k in ks]
    print(f'W_proj.{l} frac', np.array(fr))
print('random baseline', np.array(ks)/384)
```
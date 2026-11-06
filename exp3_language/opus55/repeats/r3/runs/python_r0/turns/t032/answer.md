```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=1, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for (l,j) in [(3,5),(3,1),(3,0),(3,2),(3,3),(3,4)]:
    Wo=hm(l,j)[3]; OVo=Wo@hm(l,j)[2]
    e=(Up[:,:44].T@OVo)**2; e=e.sum(1)/ (np.linalg.norm(OVo)**2/384)
    print(f'L{l}H{j}', e)
# also MLP2 output and W_o.2 all
for nm in ['W_proj.2','W_o.2','W_o.3']:
    M=W[nm]; e=((Up[:,:44].T@M)**2).sum(1)/(np.linalg.norm(M)**2/384)
    print(nm, e)
```
```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=1, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Wp=W['W_proj.3'].copy(); r=np.linalg.norm(Wp,axis=1); out=np.argsort(-r)[:8]
M=Wp.copy(); M[out]=0
Uc,Sc,_=np.linalg.svd(M,full_matrices=False)
print('sv', Sc[:34])
for (l,j) in [(3,5),(3,1),(3,0),(2,1),(3,3)]:
    OVo=hm(l,j)[3]@hm(l,j)[2]; OVo=OVo.copy(); OVo[out]=0
    e=((Uc[:,:40].T@OVo)**2).sum(1)/(np.linalg.norm(OVo)**2/376)
    print(f'L{l}H{j}', e)
```
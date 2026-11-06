```python
import numpy as np
hd=64
np.set_printoptions(linewidth=200, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
U=Up[:,:32]
for (l,j) in [(3,5),(3,1),(2,1),(3,0),(3,2),(3,3),(3,4)]:
    Wq,Wk,Wv,Wo=hm(l,j); OV=Wo@Wv
    s=np.linalg.svd(U.T@OV,compute_uv=False)
    s2=np.linalg.svd(OV,compute_uv=False)
    print(f'L{l}H{j} U^T OV sv:', s[:32])
    print(f'    frac of OV energy in U: {np.linalg.norm(U.T@OV)**2/np.linalg.norm(OV)**2:.2f} (base {32/384:.2f}); OV sv:', s2[:12])
```
```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for (l,j) in [(3,5),(3,1)]:
    OVb=hm(l,j)[3]@hm(l,j)[2]
    for k in [28,32,40,60]:
        s=np.linalg.svd(Up[:,:k].T@OVb,compute_uv=False)
        print(f'L{l}H{j} k={k}', s[:36])
# Combined copy map: stack the two heads
OVs=np.concatenate([Up[:,:60].T@(hm(3,5)[3]@hm(3,5)[2]), Up[:,:60].T@(hm(3,1)[3]@hm(3,1)[2])],1)
print('stack output-side', np.linalg.svd(OVs,compute_uv=False)[:40])
```
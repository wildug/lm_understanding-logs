```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
A=np.concatenate([hm(3,5)[3]@hm(3,5)[2]/np.linalg.norm(hm(3,5)[3]@hm(3,5)[2]), hm(3,1)[3]@hm(3,1)[2]/np.linalg.norm(hm(3,1)[3]@hm(3,1)[2])],1)
Ua,Sa,_=np.linalg.svd(A,full_matrices=False)
print('copy stack sv', Sa[:40])
for k in [24,28,32,36,40]:
    c=np.linalg.svd(Ua[:,:k].T@Up[:,:k],compute_uv=False)
    print(k, c)
# also each copy head separately vs W_proj.3 top 40
for (l,j) in [(3,5),(3,1),(3,0),(3,3)]:
    Uh,Sh,_=np.linalg.svd(hm(l,j)[3]@hm(l,j)[2])
    c=np.linalg.svd(Uh[:,:40].T@Up[:,:40],compute_uv=False)
    print(f'L{l}H{j} top40 vs Wproj3 top40', c[:36])
```
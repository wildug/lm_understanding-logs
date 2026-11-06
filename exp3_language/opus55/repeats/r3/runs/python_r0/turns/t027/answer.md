```python
import numpy as np
hd=64
np.set_printoptions(linewidth=200, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T34=orth(np.concatenate([OV[j]/np.linalg.norm(OV[j]) for j in [1,5]]),36)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False); U=Up[:,:36]
for (l,j) in [(3,5),(3,1),(2,1),(3,0),(3,3)]:
    Wq,Wk,Wv,Wo=hm(l,j)
    C=U.T@(Wo@Wv)@T34.T
    print(f'L{l}H{j} C sv', np.linalg.svd(C,compute_uv=False))
    M=T34@(Wq.T@Wk)@OV[5]@T34.T
    print(f'   M sv', np.linalg.svd(M,compute_uv=False))
```
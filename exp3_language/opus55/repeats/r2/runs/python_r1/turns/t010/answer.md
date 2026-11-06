```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
def outsp(M,k): return np.linalg.svd(M,full_matrices=False)[0][:,:k]
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5)]),16)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),28)
src={'P':P,'T':T,'prev':outsp(np.hstack([ov(0,1),ov(0,5)]),24),'avg':outsp(np.hstack([ov(0,4),ov(0,0)]),4),
     'L1':outsp(np.hstack([ov(1,j) for j in range(6)]),32),'M0':outsp(W['W_proj.0'],32)}
def frac(M,B):
    u,s,vt=np.linalg.svd(M,full_matrices=False); top=vt[:8]*s[:8,None]
    return np.linalg.norm(top@B)**2/(top**2).sum()
print('base',{k:round(B.shape[1]/384,2) for k,B in src.items()})
for l in [2,3]:
    for j in range(6):
        r=[]
        for m in 'qkv':
            M=rd(f'W_{m}',l,j); r.append(m+':'+' '.join(f'{k}{frac(M,B):.2f}' for k,B in src.items()))
        print(f'L{l}H{j} '+' | '.join(r))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def ov(l,j):
    g=W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@(W[f'W_v.{l}'][j*hd:(j+1)*hd]*g)
Uo,So,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
writers={'proj2':W['W_proj.2'],'proj1':W['W_proj.1'],'proj0':W['W_proj.0'],
         'L3H0':ov(3,0),'L3H4':ov(3,4),'L2all':np.hstack([ov(2,j) for j in range(6)]),'L1all':np.hstack([ov(1,j) for j in range(6)])}
U=Uo[:,:40]
print("dir  So   "+"  ".join(f"{k:>6}" for k in writers))
norms={k:np.linalg.norm(M) for k,M in writers.items()}
for d in range(40):
    print(f"{d:3d} {So[d]:5.2f} "+"  ".join(f"{np.linalg.norm(U[:,d]@M)/norms[k]*np.sqrt(384):6.2f}" for k,M in writers.items()))
```
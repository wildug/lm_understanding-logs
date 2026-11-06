```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
def ov(l,j):
    g=W[f'ln1_w.{l}']
    return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@(W[f'W_v.{l}'][j*hd:(j+1)*hd]*g)
writers={'proj3':W['W_proj.3'],'L3H3':ov(3,3),'L3H4':ov(3,4),'L3H0':ov(3,0),'L3H1':ov(3,1),'L3H2':ov(3,2),'L3H5':ov(3,5),'proj2':W['W_proj.2']}
for r in [30,36]:
    Ps=sum(colsp(M,r)@colsp(M,r).T for M in writers.values())
    ev=np.linalg.eigvalsh(Ps)[::-1]
    print(f"r={r} sum of {len(writers)} projectors, top eig:",ev[:40])
# pairwise with proj3 for each writer at r=30
U=colsp(W['W_proj.3'],30)
for k,M in writers.items():
    c=np.linalg.svd(U.T@colsp(M,30),compute_uv=False)
    print(k, "num cos>0.5:",(c>0.5).sum(), "cos[20:30]",c[20:30])
```
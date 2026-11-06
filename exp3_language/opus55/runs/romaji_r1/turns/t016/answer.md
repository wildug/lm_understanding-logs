```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
H0=[head(0,j) for j in range(6)]
dirs={}
for j in range(6):
    for nm,M in zip('qkv',H0[j][:3]):
        U,S,Vt=np.linalg.svd(M); dirs[f'{nm}{j}']=Vt[0]
# subspaces
subs={}
for j in range(6):
    for nm,M in zip('qkv',H0[j][:3]):
        subs[f'{nm}{j}']=rowsp(M,8)
for d in ['k1','k2','k4','k5','q1','q5','v1','v5','k0','q0']:
    print(d, " ".join(f"{s}:{np.linalg.norm(subs[s].T@dirs[d])**2:.2f}" for s in subs if s!=d))
# also top singular values of Wk for H1,H2,H4 and how much of 2nd direction etc
```
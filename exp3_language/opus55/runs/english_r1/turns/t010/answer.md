```python
import numpy as np
lw=W['ln1_w.0']
def blk(n,j): return W[f'{n}.0'][64*j:64*j+64]*lw
Q2,K2,V2=blk('W_q',2),blk('W_k',2),blk('W_v',2)
for nm,M in [('Q2',Q2),('K2',K2),('V2',V2),('Q3',blk('W_q',3)),('K3',blk('W_k',3)),('V3',blk('W_v',3))]:
    print(nm,np.round(np.linalg.svd(M,compute_uv=False)[:30],2))
def top(M,k): 
    u,s,vt=np.linalg.svd(M); return vt[:k].T
OVu=sum(W['W_o.0'][:,64*j:64*j+64]@(W['W_v.0'][64*j:64*j+64]*lw) for j in [0,1,4,5])
Su=top(OVu,3)
SQ=top(Q2,20); SK=top(K2,20); SV=top(V2,10)
def ang(A,B): return np.round(np.linalg.svd(A.T@B,compute_uv=False),2)
print('Su vs SQ2',ang(Su,SQ)); print('Su vs SK2',ang(Su,SK)); print('SV2 vs SQ2',ang(SV,SQ)); print('SV2 vs SK2', ang(SV,SK))
print('SQ2 vs SK2',ang(SQ,SK))
```
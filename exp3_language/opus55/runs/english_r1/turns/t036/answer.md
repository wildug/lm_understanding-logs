```python
import numpy as np
S=np.concatenate([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s=np.linalg.svd(S,compute_uv=False)
sig=0.02*0.86; edge=sig*(np.sqrt(S.shape[0])+np.sqrt(384))
print('edge',edge); print(np.round(s[:120],2))
print('count>1.1edge',(s>1.1*edge).sum())
Sv=W['W_v.0']; s=np.linalg.svd(Sv,compute_uv=False); edge=sig*(np.sqrt(384)+np.sqrt(384))
print('W_v.0 raw edge',edge,np.round(s[:80],2)); print('count>1.1edge',(s>1.1*edge).sum())
# W_v.0 excluding head 2 rows and with head 2 only
Sv5=np.concatenate([W['W_v.0'][64*j:64*j+64] for j in [0,1,3,4,5]]); s=np.linalg.svd(Sv5,compute_uv=False); edge=sig*(np.sqrt(320)+np.sqrt(384))
print('W_v.0 w/o H2 edge',round(edge,2),np.round(s[:60],2))
```
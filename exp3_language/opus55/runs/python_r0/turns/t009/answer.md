```python
import numpy as np
def rs(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def angles(A,B):
    s=np.linalg.svd(A.T@B,compute_uv=False); return s
Vh=[W['W_v.0'][j*64:(j+1)*64] for j in range(6)]
Qh=[W['W_q.0'][j*64:(j+1)*64] for j in range(6)]
Kh=[W['W_k.0'][j*64:(j+1)*64] for j in range(6)]
k=30
S1=rs(Vh[1],k);S5=rs(Vh[5],k)
print('cos principal angles V1 vs V5 (k=30):',np.round(angles(S1,S5),2))
Sv=rs(W['W_v.0'],30)
for j in range(6):
    print('head',j,'Q top20 in Vall30',np.round(np.linalg.norm(Sv.T@rs(Qh[j],20),axis=0).mean(),2),'K',np.round(np.linalg.norm(Sv.T@rs(Kh[j],20),axis=0).mean(),2),'V',np.round(np.linalg.norm(Sv.T@rs(Vh[j],20),axis=0).mean(),2))
# random baseline: 30-dim subspace captures sqrt(30/384)=0.28 on average
print('baseline',np.sqrt(30/384))
```
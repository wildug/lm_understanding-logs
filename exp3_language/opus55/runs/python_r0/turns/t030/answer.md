```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
U2,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
for j in [0,3,4]:
    OV=W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j); _,sv,vh=svd(OV)
    D=vh[:3].T
    print(f'L0H{j} top3 V-in dirs: cos with T',np.round(np.linalg.norm(T.T@D,axis=0),2),' with P',np.round(np.linalg.norm(P.T@D,axis=0),2))
# per-dim of T: how much is each T basis vector (sorted by sv) explained by L0H4/L0H0 V-in top3?
D=np.hstack([svd(W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j))[2][:3].T for j in [0,3,4]])
Dq=np.linalg.qr(D)[0]
print('T basis vectors (by sv rank) overlap with positional L0H0/3/4 V-in space:',np.round(np.linalg.norm(Dq.T@T,axis=0),2))
print('S2',np.round(S2[:30],2))
# Also: does the 1-vector (LN centering direction) / lw direction lie in T?
one=np.ones(384)/np.sqrt(384); lw=W['ln1_w.0']; lwn=lw/np.linalg.norm(lw); lb=W['ln1_b.0']; lbn=lb/np.linalg.norm(lb)
print('|T^T 1| %.2f |T^T lw| %.2f |T^T lb| %.2f'%(np.linalg.norm(T.T@one),np.linalg.norm(T.T@lwn),np.linalg.norm(T.T@lbn)))
```
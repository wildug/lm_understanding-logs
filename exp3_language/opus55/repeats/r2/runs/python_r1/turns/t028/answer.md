```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
X=np.linalg.svd((rd('W_q',0,0).T@rd('W_k',0,0))@T,full_matrices=False)[2][0]
for j in range(6):
    A=rd('W_q',0,j).T@rd('W_k',0,j)
    TqPk=T.T@A@P; PqTk=P.T@A@T; TT=T.T@A@T
    u,s,vt=np.linalg.svd(TqPk,full_matrices=False)
    u2,s2,vt2=np.linalg.svd(PqTk,full_matrices=False)
    print(f'L0H{j} TqPk sv {s[0]:.2f},{s[1]:.2f} |cos(X,qdir0)| {abs(u[:,0]@X):.2f} {abs(u[:,1]@X):.2f} | PqTk sv {s2[0]:.2f},{s2[1]:.2f} |cos(X,kdir0)| {abs(vt2[0]@X):.2f} {abs(vt2[1]@X):.2f} | TT X->X {X@TT@X:+.3f} TTnorm {np.linalg.norm(TT):.2f}')
```
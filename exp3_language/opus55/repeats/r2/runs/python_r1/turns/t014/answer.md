```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
g=W['ln1_w.0']; b=W['ln1_b.0']
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,1),rd('W_v',0,5)]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
for j in range(6):
    Q=rd('W_q',0,j); K=rd('W_k',0,j); A=Q.T@K
    qb=W['W_q.0'][j*hd:(j+1)*hd]@b; kp=K.T@qb   # key preference from query bias (xhat coords)
    blk={n:np.linalg.norm(X.T@A@Y) for n,(X,Y) in {'PP':(P,P),'PqTk':(P,T),'TqPk':(T,P),'TT':(T,T)}.items()}
    tt=T.T@A@T; e=np.linalg.svd(tt,compute_uv=False)
    print(f'L0H{j} '+' '.join(f'{k}{v:.2f}' for k,v in blk.items())+f' | TT sv {e[0]:.2f} {e[1]:.2f} {e[2]:.2f} | keypref |kp| {np.linalg.norm(kp):.2f} inT {np.linalg.norm(T.T@kp)**2/np.linalg.norm(kp)**2:.2f} inP {np.linalg.norm(P.T@kp)**2/np.linalg.norm(kp)**2:.2f}')
```
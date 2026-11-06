```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
QKs=np.vstack([g('W_q.0',1),g('W_k.0',1),g('W_q.0',5),g('W_k.0',5)])
_,S,Vt=svd(QKs); P=Vt[:22].T
Vs=np.vstack([g('W_v.0',1),g('W_v.0',5)])
Pc=np.eye(384)-P@P.T
_,S2,Vt2=svd(Vs@Pc); T=Vt2[:27].T
lb=W['ln1_b.0']; lbn=lb/np.linalg.norm(lb)
lw=W['ln1_w.0']; lwn=lw/np.linalg.norm(lw)
for j in [0,2,3,4]:
    OV=W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j)
    U,Sv,Vh=svd(OV)
    for r in range(3):
        v=Vh[r]
        print(f'L0H{j} OV sv{r} {Sv[r]:.2f}: in-dir |P| {np.linalg.norm(P.T@v):.2f} |T| {np.linalg.norm(T.T@v):.2f} rest {np.sqrt(max(0,1-np.linalg.norm(P.T@v)**2-np.linalg.norm(T.T@v)**2)):.2f}  cos(ln1_b) {v@lbn:.2f} cos(lw) {v@lwn:.2f}')
# overlap of in-dirs between heads
dirs={j:svd(W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j))[2][:2] for j in [0,3,4]}
for a in [0,3,4]:
    for b in [0,3,4]:
        if a<b: print(a,b,'principal cos of 2-dim in-subspaces',np.round(np.linalg.svd(dirs[a]@dirs[b].T,compute_uv=False),2))
```
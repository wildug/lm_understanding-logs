```python
import numpy as np
hd=64
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
l=0
w=W['ln1_w.0']; b=W['ln1_b.0']
def hmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s], W[f'W_k.{l}'][s], W[f'W_v.{l}'][s], W[f'W_o.{l}'][:,s]
hm={j:hmats(0,j) for j in range(6)}
Ws={j:(hm[j][0]*w,hm[j][1]*w,hm[j][2]*w,hm[j][3]) for j in range(6)}
P=topin(np.vstack([Ws[1][0],Ws[1][1],Ws[5][0],Ws[5][1]]),16)
E=topin(np.hstack([topin(Ws[5][3]@Ws[5][2],20),topin(Ws[1][3]@Ws[1][2],20)]).T,28)
for j in range(6):
    Wq,Wk,Wv,Wo=hm[j]
    qc=Wq@b; kc=Wk@b
    kpref=(Wk*w).T@qc   # score contribution = kpref . xhat_j  /8
    qpref=(Wq*w).T@kc
    # compare to typical size: B's top singular value
    Bm=(Wq*w).T@(Wk*w); top=np.linalg.svd(Bm,compute_uv=False)[0]
    print(f'L0H{j} |qc|={np.linalg.norm(qc):.2f} |kpref|={np.linalg.norm(kpref):.3f} inP={np.linalg.norm(P.T@kpref)**2/np.linalg.norm(kpref)**2:.2f} inE={np.linalg.norm(E.T@kpref)**2/np.linalg.norm(kpref)**2:.2f}  |qpref|={np.linalg.norm(qpref):.3f} topB={top:.2f}')
```
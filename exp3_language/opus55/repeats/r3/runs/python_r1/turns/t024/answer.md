```python
import numpy as np
hd=64
def raw(l,j):
    s=slice(j*hd,(j+1)*hd); return W[f'W_q.{l}'][s], W[f'W_k.{l}'][s], W[f'W_v.{l}'][s], W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
w0=W['ln1_w.0']
hm0={j:raw(0,j) for j in range(6)}
P=topin(np.vstack([hm0[1][0]*w0,hm0[1][1]*w0,hm0[5][0]*w0,hm0[5][1]*w0]),16)
E=topin(np.hstack([topin(hm0[5][3]@(hm0[5][2]*w0),20),topin(hm0[1][3]@(hm0[1][2]*w0),20)]).T,28)
for l in range(4):
    w=W[f'ln1_w.{l}']; b=W[f'ln1_b.{l}']
    for j in range(6):
        q,k,v,o=raw(l,j)
        qb=q@b
        kpref=w*(k.T@qb)/8      # score = kpref . xhat_j
        # compare with typical varying-QK magnitude: frobenius of (q*w).T@(k*w)/8
        QK=(q*w).T@(k*w)/8
        print(f'L{l}H{j} |qb|={np.linalg.norm(qb):.2f} |kpref|={np.linalg.norm(kpref):.3f} topQKsv={np.linalg.svd(QK,compute_uv=False)[0]:.3f} kpref inE={np.linalg.norm(E.T@kpref)**2/np.linalg.norm(kpref)**2:.2f} inP={np.linalg.norm(P.T@kpref)**2/np.linalg.norm(kpref)**2:.2f} kurt={(kpref**4).sum()/(kpref**2).sum()**2*384:.1f} top dims {np.argsort(-np.abs(kpref))[:4].tolist()}')
```
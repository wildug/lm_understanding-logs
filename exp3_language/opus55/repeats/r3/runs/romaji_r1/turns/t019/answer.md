```python
import numpy as np
w0=W['ln1_w.0']
sa=slice(192,256)
V3=W['W_v.0'][sa]*w0; OV3=W['W_o.0'][:,sa]@V3
_,_,vt=np.linalg.svd(V3); T=vt[:20].T    # residual token directions read by H3's V (approx)
def pdscore(A):
    S=(A+A.T)/2
    return np.trace(A)/(np.linalg.norm(A)*np.sqrt(A.shape[0])), np.linalg.norm(A)
print('head: induction(tok->H3 prev) | duplicate(tok->tok) | prev-match(H3o->H3o)')
for l in range(1,4):
    w=W[f'ln1_w.{l}']
    for h in range(6):
        s=slice(64*h,64*h+64)
        Q=W[f'W_q.{l}'][s]*w; K=W[f'W_k.{l}'][s]*w
        M=Q.T@K
        ind=T.T@M@OV3@T
        dup=T.T@M@T
        pm=T.T@OV3.T@M@OV3@T
        a,na=pdscore(ind); b,nb=pdscore(dup); c,nc=pdscore(pm)
        print(f'L{l}H{h}  ind {a:+.2f} (|{na:.2f}|)   dup {b:+.2f} (|{nb:.2f}|)   prevmatch {c:+.2f} (|{nc:.2f}|)')
```
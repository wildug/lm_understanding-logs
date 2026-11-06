```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2)
u,s,vt=np.linalg.svd(O@V); T=vt[:20].T; X=u[:,:20]
Ua,Sa,Vat=np.linalg.svd(Q.T@K); Ab=np.linalg.svd(np.hstack([Ua[:,:14],Vat[:14].T]))[0][:,:20]
Bc=np.hstack([(lambda h: h[3]@h[2])(hh(0,j)) for j in [0,1,4,5]]); Z=np.linalg.svd(Bc)[0][:,:4]
def fr(v,S): return np.linalg.norm(S.T@v)**2/np.linalg.norm(v)**2
for l in range(4):
    lb=W[f'ln1_b.{l}']
    for j in range(6):
        s_=slice(j*hd,(j+1)*hd)
        Qh,Kh,Vh,Oh=hh(l,j)
        qb=W[f'W_q.{l}'][s_]@lb
        kp=Kh.T@qb/8
        QKn=np.linalg.svd(Qh.T@Kh/8,compute_uv=False)[0]
        print(f'L{l}H{j} |qbias| {np.linalg.norm(qb):.2f} |Qx| typ {np.linalg.norm(Qh):.2f} keypref norm {np.linalg.norm(kp):.3f} (QK top sv {QKn:.3f}) frac A {fr(kp,Ab):.2f} T {fr(kp,T):.2f} X {fr(kp,X):.2f} Z {fr(kp,Z):.2f}')
```
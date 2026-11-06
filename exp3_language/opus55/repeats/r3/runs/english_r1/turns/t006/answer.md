```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2)
OV2=O@V
u,s,vt=np.linalg.svd(OV2)
T=vt[:24].T              # token-ish input subspace
Uq,Sq,Vkt=np.linalg.svd(Q.T@K)
Pq=Uq[:,:20]; Pk=Vkt[:20].T
print('overlap T vs pos(q) %.2f vs pos(k) %.2f'%(np.sum((T.T@Pq)**2)/24,np.sum((T.T@Pk)**2)/24))
print('overlap Pq vs Pk %.2f'%(np.sum((Pq.T@Pk)**2)/20))
X=OV2@T  # prev-token feature directions in residual (output of L0H2)
rng=np.random.default_rng(0)
def stat(M):
    return np.trace(M)/np.linalg.norm(M)
print('head : tok->prevtok(K-ind)  tok->tok  prevtok->prevtok | rand baseline for K-ind')
for l in range(1,4):
    for j in range(6):
        Qh,Kh,Vh,Oh=hh(l,j); QK=Qh.T@Kh
        a=stat(T.T@QK@X); b=stat(T.T@QK@T); c=stat(X.T@QK@X)
        na=np.linalg.norm(T.T@QK@X)/np.linalg.norm(X); nb=np.linalg.norm(T.T@QK@T)
        rb=[]
        for _ in range(5):
            Rq,_=np.linalg.qr(rng.standard_normal((d,24)))
            rb.append(stat(Rq.T@QK@(OV2@Rq)))
        print(f'L{l}H{j}: Kind {a:6.2f} (|M| {na:.2f})  tt {b:6.2f} (|M| {nb:.2f})  pp {c:6.2f}   rand {np.mean(rb):5.2f}+-{np.std(rb):.2f}')
```
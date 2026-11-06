```python
import numpy as np
np.set_printoptions(linewidth=200)
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
Q,K,V,O=hh(0,2); OV02=O@V
Ua,Sa,Vat=np.linalg.svd(Q.T@K)
Ab=np.linalg.svd(np.hstack([Ua[:,:20],Vat[:20].T]))[0][:,:20]; PA=np.eye(d)-Ab@Ab.T
u,s,vt=np.linalg.svd(OV02@PA); T=vt[:22].T
Xt=OV02@T
Bc=np.hstack([(lambda h: h[3]@h[2])(hh(0,j)) for j in [0,1,4,5]]); Z=np.linalg.svd(Bc)[0][:,:4]
def st(M): 
    ev=np.linalg.eigvals(M); return np.trace(M)/np.linalg.norm(M), ev.real.sum()/np.abs(ev).sum(), np.linalg.norm(M)
rng=np.random.default_rng(0)
print('head | xt(q prev==k cur) | tx(induction) | tt | xx   each: trace/fro, eig-real-frac, |M|')
for l in range(1,4):
    for j in range(6):
        Qh,Kh,Vh,Oh=hh(l,j); QK=Qh.T@Kh/8
        r=[st(Xt.T@QK@T), st(T.T@QK@Xt), st(T.T@QK@T), st(Xt.T@QK@Xt)]
        lb=W[f'ln1_b.{l}']; qb=W[f'W_q.{l}'][j*hd:(j+1)*hd]@lb; kp=Kh.T@qb/8
        print(f'L{l}H{j} '+' | '.join(f'{a:5.2f} {b:5.2f} {c:.3f}' for a,b,c in r)+f' | kpA {np.linalg.norm(Ab.T@kp):.2f} kpZ {np.linalg.norm(Z.T@kp):.2f} kpT {np.linalg.norm(T.T@kp):.2f}')
```
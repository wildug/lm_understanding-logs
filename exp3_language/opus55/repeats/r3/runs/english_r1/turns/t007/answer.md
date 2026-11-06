```python
import numpy as np
H=6; hd=64; d=384
P=np.eye(d)-np.ones((d,d))/d
def hh(l,j):
    s=slice(j*hd,(j+1)*hd); lw=W[f'ln1_w.{l}']
    return (W[f'W_q.{l}'][s]*lw)@P, (W[f'W_k.{l}'][s]*lw)@P, (W[f'W_v.{l}'][s]*lw)@P, W[f'W_o.{l}'][:,s]
OVs={j:(lambda h: h[3]@h[2])(hh(0,j)) for j in range(6)}
Bc=np.hstack([OVs[j] for j in [0,1,4,5]])
u,s,_=np.linalg.svd(Bc); print('broad out sv',np.round(s[:10],2))
Z=u[:,:5]
for k in range(5):
    i=np.argsort(-np.abs(Z[:,k]))[:6]; print(' Z',k,i,np.round(Z[i,k],2))
u2,s2,vt2=np.linalg.svd(OVs[2]); T=vt2[:24].T; X=u2[:,:24]
np.set_printoptions(linewidth=200)
for l in range(1,4):
    for j in range(6):
        Qh,Kh,Vh,Oh=hh(l,j); QK=Qh.T@Kh/8; OV=Oh@Vh
        tot=np.linalg.norm(QK)
        zz=Z.T@QK@Z
        ev=np.linalg.eigvals(zz)
        f=lambda A,B: np.linalg.norm(A.T@QK@B)/tot
        print(f'L{l}H{j} frac ZZ {f(Z,Z):.2f} ZX {f(Z,X):.2f} XZ {f(X,Z):.2f} TT {f(T,T):.2f} XX {f(X,X):.2f} TX {f(T,X):.2f}| ZZ eig',' '.join(f'{abs(e):.2f}@{np.degrees(np.angle(e)):.0f}' for e in ev[np.argsort(-abs(ev))][:4]),
              '| OV on Z eig',' '.join(f'{e.real:.2f}' for e in sorted(np.linalg.eigvals(Z.T@OV@Z).real)[:2]),' OV T->T trace/fro %.2f X->X %.2f'%(np.trace(T.T@OV@T)/np.linalg.norm(T.T@OV@T), np.trace(X.T@OV@X)/np.linalg.norm(X.T@OV@X)))
```
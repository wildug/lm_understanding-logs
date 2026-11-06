```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
QK3=QKl(0,3)
ev,V=np.linalg.eig(QK3); idx=np.argsort(-np.abs(ev))
Fin=np.hstack([np.linalg.svd(OVl(0,j))[2][:2].T for j in [1,2,4,5]])
u,s,_=np.linalg.svd(Fin); f=u[:,:2]
seen=0
tot=0
for t in idx[:80]:
    e=ev[t]
    if e.imag<-1e-6: continue
    v=V[:,t]
    if abs(e.imag)>1e-6:
        Pl=np.linalg.qr(np.stack([v.real,v.imag],1))[0]
    else:
        Pl=(v.real/np.linalg.norm(v.real))[:,None]
    ov=np.linalg.norm(f.T@Pl)**2
    tot+=ov
    if ov>0.03: print(f'eig {abs(e):.2f}@{np.degrees(np.angle(e)):.0f}: f-overlap {ov:.2f}')
print('total f captured by these eig-planes (sum, can exceed due to nonorth):', round(tot,2))
# Also the L0H0 top real eigvecs
ev0,V0=np.linalg.eig(QKl(0,0)); i0=np.argsort(-np.abs(ev0))
for t in i0[:6]:
    v=V0[:,t].real; v/=np.linalg.norm(v)
    print(f'L0H0 eig {ev0[t]:.2f}: f-overlap {np.linalg.norm(f.T@v)**2:.2f}')
```
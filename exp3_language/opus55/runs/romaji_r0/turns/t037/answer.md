```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
QK3=QKl(0,3)
ev,V=np.linalg.eig(QK3); idx=np.argsort(-np.abs(ev))
planes=[]
for t in idx[:60]:
    if ev[t].imag>1e-6 and abs(ev[t])>0.1:
        v=V[:,t]; Pl=np.linalg.qr(np.stack([v.real,v.imag],1))[0]; planes.append(Pl)
def rot(M):
    a=(M[0,0]+M[1,1])/2; b=(M[1,0]-M[0,1])/2
    return np.arctan2(b,a), np.hypot(a,b)
om=np.array([rot(Pl.T@QK3@Pl)[0] for Pl in planes])
print('n planes',len(planes),' omegas(deg)',np.degrees(om).round(0))
D=np.arange(0,13)
for l in range(4):
    for j in range(6):
        QK=QKl(l,j)
        A=np.array([rot(Pl.T@QK@Pl) for Pl in planes])
        prof=np.array([(A[:,1]*np.cos(A[:,0]-d*om)).sum() for d in D])
        print(f'L{l}H{j} offset profile Δ=0..12:', prof.round(2), ' argmax', D[np.argmax(prof)], ' total mag %.2f'%A[:,1].sum())
```
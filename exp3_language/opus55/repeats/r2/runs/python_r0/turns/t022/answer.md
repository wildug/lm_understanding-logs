```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
w=W['ln1_w.0']
q0=W['W_q.0']*w; k0=W['W_k.0']*w
QK={j:q0[S(j)].T@k0[S(j)] for j in range(6)}
ev,V=np.linalg.eig(QK[5]); idx=np.argsort(-np.abs(ev))
planes=[];seen=[]
for i in idx:
    e=ev[i]
    if abs(e.imag)<1e-6 or e.imag<0: continue
    B,_=np.linalg.qr(np.stack([V[:,i].real,V[:,i].imag],1))
    planes.append(B)
    if len(planes)>=16: break
def rot(M):
    return (M[0,0]+M[1,1])/2, (M[1,0]-M[0,1])/2
om=[]
for B in planes:
    c,s=rot(B.T@QK[5]@B); om.append(np.arctan2(s,c))
om=np.array(om); print('omega (deg) from H5 planes', np.degrees(om).round(0))
deltas=np.arange(0,40)
for h in range(6):
    f=np.zeros(len(deltas))
    for B,o in zip(planes,om):
        c,s=rot(B.T@QK[h]@B)
        # score for key at offset d: c*cos(o*d)+s*sin(o*d) (convention: H5 peak at d=1 since its own (c,s) has angle o)
        f+=c*np.cos(o*deltas)+s*np.sin(o*deltas)
    print(f'L0H{h} profile d=0..39:', f.round(1))
```
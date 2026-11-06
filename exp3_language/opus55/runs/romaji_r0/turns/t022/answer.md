```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
QK3=QKl(0,3)
ev,V=np.linalg.eig(QK3); idx=np.argsort(-np.abs(ev))
planes=[]
for t in idx[:30]:
    if ev[t].imag>1e-6:
        v=V[:,t]; planes.append((np.degrees(np.angle(ev[t])), np.linalg.qr(np.stack([v.real,v.imag],1))[0]))
planes=planes[:12]
print('L0H3 plane angles:', [round(a) for a,_ in planes])
def rot(M):
    a=(M[0,0]+M[1,1])/2; b=(M[1,0]-M[0,1])/2
    return np.degrees(np.arctan2(b,a)), np.hypot(a,b)
for l in range(4):
    for j in range(6):
        QK=QKl(l,j)
        out=[]
        for a,Pl in planes:
            M=Pl.T@QK@Pl; ang,mag=rot(M)
            # align sign convention to the L0H3 eigen angle sign
            out.append(f'{ang:+4.0f}/{mag:.2f}')
        print(f'L{l}H{j}', ' '.join(out))
```
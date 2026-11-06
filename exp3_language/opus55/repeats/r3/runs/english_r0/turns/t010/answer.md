```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
A=QK(0,2)
ev,V=np.linalg.eig(A)
idx=np.argsort(-np.abs(ev)); ev=ev[idx]; V=V[:,idx]
planes=[];angs=[]
used=set()
for i,e in enumerate(ev[:40]):
    if e.imag>1e-6:
        v=V[:,i]; B=np.stack([v.real,v.imag],1); Q,_=np.linalg.qr(B)
        planes.append(Q); angs.append(np.degrees(np.angle(e)))
print('L0H2 planes angles',np.round(angs,0))
# orthogonality between planes
Pall=np.hstack(planes); print('planes gram offdiag max',np.round(np.abs(Pall.T@Pall-np.eye(Pall.shape[1])).max(),2))
def block_angle(M,Q):
    B=Q.T@M@Q
    ang=np.degrees(np.arctan2(B[1,0]-B[0,1],B[0,0]+B[1,1]))
    mag=np.linalg.norm(B)
    return ang,mag
for l in range(4):
    for j in range(6):
        M=QK(l,j); res=[block_angle(M,Q) for Q in planes[:12]]
        print(f'L{l}H{j}',' '.join(f'{a:+4.0f}/{m:.2f}' for a,m in res))
```
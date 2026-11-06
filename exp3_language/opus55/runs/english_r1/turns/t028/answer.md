```python
import numpy as np
def heads(l):
    lw=W[f'ln1_w.{l}']
    Q=W[f'W_q.{l}']*lw[None,:]; K=W[f'W_k.{l}']*lw[None,:]
    return [(Q[64*j:64*j+64],K[64*j:64*j+64]) for j in range(6)]
HS=[heads(l) for l in range(4)]
Q2,K2=HS[0][2]
u,s,vt=np.linalg.svd(np.concatenate([Q2,K2])); P=vt[:24].T
M2=P.T@Q2.T@K2@P
ev,evec=np.linalg.eig(M2)
idx=[i for i in np.argsort(-np.abs(ev)) if np.angle(ev[i])>0.01]  # one of each conjugate pair
planes=[]
for i in idx[:10]:
    v=evec[:,i]; a=np.real(v); b=np.imag(v)
    # orthonormal basis of plane in residual coords
    Bm=np.linalg.qr(np.stack([P@a,P@b],1))[0]
    planes.append((np.degrees(np.angle(ev[i])),abs(ev[i]),Bm))
print('L0H2 planes (angle,|eig|):',[(round(a),round(m,1)) for a,m,_ in planes])
def plane_angle(M,Bm):
    m=Bm.T@M@Bm  # 2x2
    # rotation-like part: decompose
    e=np.linalg.eigvals(m)
    return m
for l in range(4):
    for h in range(6):
        Q,K=HS[l][h]; M=Q.T@K
        row=[]
        for ang,mag,Bm in planes:
            m=Bm.T@M@Bm
            # fit m ~ r*[[cos,-sin],[sin,cos]] + sym; take antisym/sym parts
            c=(m[0,0]+m[1,1])/2; sgn=(m[1,0]-m[0,1])/2
            row.append(f'{np.degrees(np.arctan2(sgn,c)):+4.0f}/{np.hypot(c,sgn):.2f}')
        # also orientation check for L0H2 itself
        print(f'L{l}H{h}',' '.join(row))
```
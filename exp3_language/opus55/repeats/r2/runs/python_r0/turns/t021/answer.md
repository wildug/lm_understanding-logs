```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
q0,k0,v0,o0=F[0]
QK1=q0[S(1)].T@k0[S(1)]; QK5=q0[S(5)].T@k0[S(5)]
def planes(M,n):
    ev,V=np.linalg.eig(M); idx=np.argsort(-np.abs(ev)); out=[];seen=[]
    for i in idx:
        e=ev[i]
        if any(np.isclose(e,np.conj(s)) for s in seen): continue
        seen.append(e); v=V[:,i]
        B=np.stack([v.real,v.imag],1) if abs(e.imag)>1e-6 else v.real[:,None]
        B,_=np.linalg.qr(B); out.append((e,B))
        if len(out)>=n: break
    return out
PL=planes(QK5,8)
for e,B in PL[:5]:
    print(f'plane of L0H5 eig {abs(e):.2f}@{np.degrees(np.angle(e)):.0f}, dim {B.shape[1]}')
    for l in range(4):
        q,k,v,o=F[l]
        row=[]
        for j in range(6):
            M=B.T@(q[S(j)].T@k[S(j)])@B
            if M.shape[0]==2:
                ev=np.linalg.eigvals(M); e2=ev[np.argmax(np.abs(ev))]
                row.append(f'H{j}:{abs(e2):.2f}@{abs(np.degrees(np.angle(e2))):.0f}')
            else: row.append(f'H{j}:{M[0,0]:.2f}')
        print(f'  L{l}',' '.join(row))
```
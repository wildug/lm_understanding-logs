```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
hm={j:headmats(0,j) for j in range(6)}
B={j:hm[j][0].T@hm[j][1] for j in range(6)}
stack=np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]])
U,S,Vt=np.linalg.svd(stack,full_matrices=False)
for m in [6,8,10,12,14]:
    P=Vt[:m].T
    B1=P.T@B[1]@P; B5=P.T@B[5]@P
    X=np.linalg.solve(B5,B1)
    ev,V=np.linalg.eig(X)
    Y5=np.linalg.solve(B5.T,B5); Y1=np.linalg.solve(B1.T,B1)
    rows=[]
    for i in range(m):
        if ev[i].imag<-1e-9: continue
        v=V[:,i]
        # Rayleigh quotient-like via least squares: Y v ≈ lam v
        l5=(v.conj()@Y5@v)/(v.conj()@v); l1=(v.conj()@Y1@v)/(v.conj()@v)
        res5=np.linalg.norm(Y5@v-l5*v)/np.linalg.norm(v); res1=np.linalg.norm(Y1@v-l1*v)/np.linalg.norm(v)
        # phase of B itself on v: v^H B v
        b5=v.conj()@B5@v; b1=v.conj()@B1@v
        rows.append(f'X={abs(ev[i]):.2f}<{np.degrees(np.angle(ev[i])):.0f} phi5={np.degrees(np.angle(l5))/2:.0f}(r{res5:.2f}) phi1={np.degrees(np.angle(l1))/2:.0f}(r{res1:.2f})')
    print(m); [print('   ',r) for r in rows]
```
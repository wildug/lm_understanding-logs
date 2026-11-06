```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={j:headmats(0,j) for j in range(6)}
P=topin(np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]]),16)
E=topin(np.hstack([topin(hm[1][3]@hm[1][2],20),topin(hm[5][3]@hm[5][2],20)]).T,28)
def pe(u): return f'P{np.linalg.norm(P.T@u)**2:.2f}/E{np.linalg.norm(E.T@u)**2:.2f}'
for j in [0,2,3,4]:
    Bm=hm[j][0].T@hm[j][1]
    U,S,Vt=np.linalg.svd(Bm)
    print(f'L0H{j}')
    for i in range(4):
        print(f'  sv{S[i]:.2f} q-side {pe(U[:,i])}  k-side {pe(Vt[i])}  q.k cos {U[:,i]@Vt[i]:+.2f}')
    U2,S2,V2=np.linalg.svd(hm[j][3]@hm[j][2])
    print('  OV in:', ' '.join(pe(V2[i]) for i in range(3)), ' OV in vs B k-side top:', np.abs(V2[:3]@Vt[:3].T).round(2).tolist())
```
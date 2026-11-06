```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def topout(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return U[:,:k]
def frac_in(M,B): return float(np.linalg.norm(M@B)**2/np.linalg.norm(M)**2)
q1,k1,v1,o1=headmats(0,1); q5,k5,v5,o5=headmats(0,5); q4,k4,v4,o4=headmats(0,4); q0,k0,v0,o0=headmats(0,0)
P=topin(np.hstack([topin(q1,10),topin(k1,10),topin(q5,10),topin(k5,10)]).T,16)
E=topin(np.hstack([topin(o1@v1,20),topin(o5@v5,20)]).T,28)
A4=topout(o4@v4,3)   # L0H4/L0H0 output dirs
A15=topout(np.hstack([o1@v1,o5@v5]),30)  # L0H1/5 outputs
A23=topout(np.hstack([headmats(0,2)[3]@headmats(0,2)[2],headmats(0,3)[3]@headmats(0,3)[2]]),15)
for j in range(6):
    q,k,v,o=headmats(1,j)
    QK=q.T@k
    # query side reading = rows of QK (left), key side = cols
    print(f'L1H{j}', 'q:', ' '.join(f'{n}={frac_in(q,B):.2f}' for n,B in [('P',P),('E',E),('A4',A4),('A15',A15),('A23',A23)]),
          '| k:', ' '.join(f'{n}={frac_in(k,B):.2f}' for n,B in [('P',P),('E',E),('A4',A4),('A15',A15),('A23',A23)]),
          '| v:', ' '.join(f'{n}={frac_in(v,B):.2f}' for n,B in [('P',P),('E',E),('A4',A4),('A15',A15),('A23',A23)]))
```
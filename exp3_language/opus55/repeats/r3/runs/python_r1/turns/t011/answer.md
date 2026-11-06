```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T, S[:k]
def overlap(A,B):  # mean squared cosine of principal angles
    s=np.linalg.svd(A.T@B,compute_uv=False); return s.round(2)
subs={}
for j in range(6):
    q,k,v,o=headmats(0,j)
    subs[(j,'q')]=topin(q,10)[0]; subs[(j,'k')]=topin(k,10)[0]; subs[(j,'v')]=topin(o@v,10)[0]
for j in [1,5,2,3]:
    print(j,'q vs k',overlap(subs[(j,'q')],subs[(j,'k')]))
    print(j,'q vs v',overlap(subs[(j,'q')],subs[(j,'v')]))
    print(j,'k vs v',overlap(subs[(j,'k')],subs[(j,'v')]))
print('1q vs 5q',overlap(subs[(1,'q')],subs[(5,'q')]))
print('1v vs 5v',overlap(subs[(1,'v')],subs[(5,'v')]))
print('1k vs 5k',overlap(subs[(1,'k')],subs[(5,'k')]))
print('1v vs 5k',overlap(subs[(1,'v')],subs[(5,'k')]))
```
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
hm=[headmats(0,j) for j in range(6)]
P=topin(np.hstack([topin(hm[1][0],10),topin(hm[1][1],10),topin(hm[5][0],10),topin(hm[5][1],10)]).T,16)
E=topin(np.hstack([topin(hm[1][3]@hm[1][2],20),topin(hm[5][3]@hm[5][2],20)]).T,28)
A4=topout(hm[4][3]@hm[4][2],3)
A1=topout(hm[1][3]@hm[1][2],25); A5=topout(hm[5][3]@hm[5][2],25)
A23=topout(np.hstack([hm[2][3]@hm[2][2],hm[3][3]@hm[3][2]]),15)
def ov(A,B): return np.linalg.svd(A.T@B,compute_uv=False)
print('A1 vs A5', ov(A1,A5).round(2))
print('A1 vs E', ov(A1,E).round(2)[:12]); print('A5 vs E', ov(A5,E).round(2)[:12])
print('A1 vs P', ov(A1,P).round(2)[:8]); print('A4 vs P', ov(A4,P).round(2)); print('A4 vs E', ov(A4,E).round(2))
fc=W['W_fc.0']*W['ln2_w.0']
for n,B in [('P',P),('E',E),('A4',A4),('A1',A1),('A5',A5),('A23',A23)]:
    print('fc0 reads',n,round(frac_in(fc,B),3), 'dim',B.shape[1], 'random expectation', round(B.shape[1]/384,3))
```
```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
lw=W['ln1_w.0']
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def VD(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_v.{l}'][s]*d
def topR(M,k):
    u,s,vt=np.linalg.svd(M); return vt[:k].T
def topL(M,k):
    u,s,vt=np.linalg.svd(M); return u[:,:k]
A=QK(0,2)
Pq=topL(A,30); Pk=topR(A,30)  # query-side and key-side read spaces
T=topR(VD(0,2),25)
def ov_overlap(X,Y): # mean squared cos of principal angles
    s=np.linalg.svd(X.T@Y,compute_uv=False); return np.round(s,2)
print('T vs Pq principal cos:',ov_overlap(T,Pq)[:12])
print('T vs Pk principal cos:',ov_overlap(T,Pk)[:12])
print('Pq vs Pk principal cos:',ov_overlap(Pq,Pk)[:30])
def proj(B): return B@B.T
PT=proj(T)
# orthonormal basis of positional-ish complement within Pq∪Pk
for j in range(6):
    M=QK(0,j); n=np.linalg.norm(M)
    tt=np.linalg.norm(PT@M@PT)/n; tq=np.linalg.norm(PT@M)/n; tk=np.linalg.norm(M@PT)/n
    pp=np.linalg.norm(proj(Pq)@M@proj(Pk))/n
    V=VD(0,j); nv=np.linalg.norm(V)
    vt=np.linalg.norm(V@PT)/nv; vp=np.linalg.norm(V@proj(Pk))/nv
    print(f'L0H{j}: QK frac T-T {tt:.2f} q-in-T {tq:.2f} k-in-T {tk:.2f} | Pq-Pk {pp:.2f} | V read in T {vt:.2f} in Pk {vp:.2f}')
# random baseline for 25-dim subspace fraction ~ sqrt(25/384)
print('baseline',np.sqrt(25/384),np.sqrt(30/384))
```
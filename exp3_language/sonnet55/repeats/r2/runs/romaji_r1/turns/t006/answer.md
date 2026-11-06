```python
import numpy as np
np.set_printoptions(linewidth=200, precision=3, suppress=True)
HEADS=6; hd=64
def head(l,j):
    s=slice(j*hd,(j+1)*hd); D1=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*D1, W[f'W_k.{l}'][s]*D1, W[f'W_v.{l}'][s]*D1, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=head(0,3)
OV3=Wo3@Wv3
U,S,Vt=np.linalg.svd(OV3)
QK3=Wq3.T@Wk3
def E(QK,PT):
    PX=np.eye(384)-PT
    tot=np.linalg.norm(QK)**2
    return [np.linalg.norm(PT@QK@PT)**2/tot, np.linalg.norm(PT@QK@PX)**2/tot, np.linalg.norm(PX@QK@PT)**2/tot, np.linalg.norm(PX@QK@PX)**2/tot]
for k in (18,24,30):
    T=Vt[:k].T; PT=T@T.T   # input-side (what OV reads)
    print("k=%d read-subspace of L0H3 OV; energy fractions of QK blocks [TT, T(q)X(k), X(q)T(k), XX]:"%k)
    for j in range(6):
        Wq,Wk,Wv,Wo=head(0,j)
        print("   L0H%d"%j, np.round(E(Wq.T@Wk,PT),3), " OV-read energy in T: %.3f"%(np.linalg.norm(Wv@T)**2/np.linalg.norm(Wv)**2), " Wq in T %.3f Wk in T %.3f"%(np.linalg.norm(Wq@T)**2/np.linalg.norm(Wq)**2,np.linalg.norm(Wk@T)**2/np.linalg.norm(Wk)**2))
# the read stack subspace: top-64 right singular vectors
R=np.vstack([head(0,j)[i] for j in range(6) for i in (0,1,2)])
_,sr,Vr=np.linalg.svd(R,full_matrices=False)
for k in (40,70):
    Sr=Vr[:k].T
    print("read-stack top-%d subspace: overlap with T24: %.3f (random %.3f)"%(k,np.linalg.norm(Sr.T@Vt[:24].T)**2/24,k/384))
# L0H3: left/right singular subspace overlap (q-side vs k-side)
Ul,Sl,Vl=np.linalg.svd(QK3)
for k in (10,20,30):
    A=Ul[:,:k]; B=Vl[:k].T
    print("L0H3 QK top-%d: overlap of q-side and k-side subspaces: %.3f (random %.3f)"%(k,np.linalg.norm(A.T@B)**2/k,k/384))
# rank-1 heads: cos between q-vector and k-vector, and overlap with L0H5 families
print()
for j in (0,1,2,4):
    Wq,Wk,_,_=head(0,j)
    Ul,Sl,Vl=np.linalg.svd(Wq.T@Wk)
    a=Ul[:,0]; b=Vl[0]
    print("L0H%d rank1: sv %.2f cos(q-vec,k-vec)=%.2f ; q-vec top dims %s ; k-vec top dims %s"%(j,Sl[0],a@b,np.argsort(-np.abs(a))[:6],np.argsort(-np.abs(b))[:6]))
# compare to L0H5 OV v1 reading direction
Wq5,Wk5,Wv5,Wo5=head(0,5)
_,S5,V5=np.linalg.svd(Wo5@Wv5)
v1=V5[0]; v2=V5[1]
for j in (0,1,2,4):
    Wq,Wk,_,_=head(0,j)
    Ul,Sl,Vl=np.linalg.svd(Wq.T@Wk)
    print("L0H%d qvec.v1(L0H5)=%.2f qvec.v2=%.2f | kvec.v1=%.2f kvec.v2=%.2f"%(j,Ul[:,0]@v1,Ul[:,0]@v2,Vl[0]@v1,Vl[0]@v2))
```
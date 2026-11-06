```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
A=np.concatenate([W['W_v.0'][S(1)],W['W_v.0'][S(5)]],0)
_,_,Vt=np.linalg.svd(A); T=Vt[:27].T
b=W['ln1_b.0']; w=W['ln1_w.0']
print('|w|=',np.linalg.norm(w),' |b|=',np.linalg.norm(b))
for j in range(6):
    Wq,Wk=W['W_q.0'][S(j)],W['W_k.0'][S(j)]
    kpref=Wk.T@(Wq@b)/8   # covector on h_j
    qpref=Wq.T@(Wk@b)/8
    print(f'L0H{j} |kpref|={np.linalg.norm(kpref):.3f} T-frac={np.linalg.norm(T.T@kpref)**2/np.linalg.norm(kpref)**2:.2f}; |Wq b|={np.linalg.norm(Wq@b):.2f} |Wk b|={np.linalg.norm(Wk@b):.2f}')
# L0H3 & L0H0 key-token preference directions: top singular vectors of QK@T (h-space), compare between heads
def kt(j):
    QK=W['W_q.0'][S(j)].T@W['W_k.0'][S(j)]
    U,s,Vh=np.linalg.svd(QK@T); return s, Vh  # Vh rows are directions in T coords
s0,V0=kt(0); s3,V3=kt(3); s2,V2=kt(2)
print('cos between top key-token dirs: H0[0]vsH3[0]',abs(V0[0]@V3[0]).round(2),' H0[1]vsH3[0]',abs(V0[1]@V3[0]).round(2),' H0[0]vsH3[1]',abs(V0[0]@V3[1]).round(2), ' H0[1]vsH3[1]',abs(V0[1]@V3[1]).round(2))
print('H2 top vs H3 top', abs(V2[0]@V3[0]).round(2), abs(V2[0]@V0[0]).round(2))
# how do these top key-token dirs relate to V-SVD order (index in T basis = sv order)
print('H3 top key dir in T coords (sv-ordered basis):', np.round(V3[0],2))
print('H0 top key dir:', np.round(V0[0],2))
print('H0 2nd key dir:', np.round(V0[1],2))
```
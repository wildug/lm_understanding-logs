```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w0=W['ln1_w.0']
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
# input subspace of L0 (unfolded, i.e. directions of x-hat)
A=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0'],W['W_fc.0']])
_,sA,vA=np.linalg.svd(A,full_matrices=False)
print('stack incl fc sv',sA[:120:5])
P_in=vA[:90].T  # 384x90
# shared 2D feature: union of L0H1,2,4,5 top-2 output dirs
F=np.hstack([np.linalg.svd(OVl(0,j))[0][:,:2] for j in [1,2,4,5]])
uF,sF,_=np.linalg.svd(F); print('F sv',sF); Fb=uF[:,:3]
# L0H3 output subspace
u3,s3,_=np.linalg.svd(OVl(0,3)); O3=u3[:,:30]
u0,s0,_=np.linalg.svd(OVl(0,0)); O0=u0[:,:20]
print('overlap Fb with P_in', np.linalg.norm(P_in.T@Fb,axis=0))
print('overlap O3 with P_in', np.linalg.norm(P_in.T@O3)**2/30, ' O0', np.linalg.norm(P_in.T@O0)**2/20)
for l in [1,2,3]:
    for j in range(6):
        QK=QKl(l,j)
        g=QK@Fb[:,:2]  # query-side vectors that pair with key feature
        n=np.linalg.norm(g,axis=0)
        def fr(B): return np.linalg.norm(B.T@g)/np.linalg.norm(g)
        print(f'L{l}H{j} |g|={n} frac in F {fr(Fb):.2f}  in P_in {fr(P_in):.2f}  in O3 {fr(O3):.2f} in O0 {fr(O0):.2f}  | key self F^T QK F:', (Fb[:,:2].T@QK@Fb[:,:2]).round(2).tolist())
```
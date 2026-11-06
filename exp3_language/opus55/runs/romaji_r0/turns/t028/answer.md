```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def orth(M,k):
    u,s,_=np.linalg.svd(M,full_matrices=False); return u[:,:k]
_,_,v3=np.linalg.svd(OVl(0,3)); _,_,v0=np.linalg.svd(OVl(0,0))
Tok=orth(np.hstack([v3[:28].T,v0[:16].T]),32)
U,s,_=np.linalg.svd(W['W_proj.3'])
L=U[:,1:32]
for j in range(6):
    M=L.T@OVl(3,j)@Tok
    print(f'L3H{j} logit<-tok sv', np.linalg.svd(M,compute_uv=False)[:30])
M=L.T@OVl(0,3)@Tok
print('L0H3 direct logit<-tok', np.linalg.svd(M,compute_uv=False)[:30])
# Also OV3 restricted to Tok
print('L0H3 OV on Tok', np.linalg.svd(OVl(0,3)@Tok,compute_uv=False))
print('L0H0 OV on Tok', np.linalg.svd(OVl(0,0)@Tok,compute_uv=False))
```
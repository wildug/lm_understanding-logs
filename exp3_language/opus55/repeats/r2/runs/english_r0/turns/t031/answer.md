```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
U,s,Vt = np.linalg.svd(o@v)
T = Vt[:40].T
q3,k3,v3,o3 = head_mats(0,3)
U3,s3,V3 = np.linalg.svd(o3@v3)
for i in range(5):
    c = T.T@V3[i]
    print('L0H3 in%d sv %.2f  |in T40| %.2f  coeffs on T dirs:'%(i,s3[i],np.linalg.norm(c)), c[:20].round(2))
# also L0H3 QK singular vectors relative to T
U,s_,Vt_=np.linalg.svd(q3.T@k3/8)
for i in range(2):
    print('L0H3 QK q-dir in T: %.2f, k-dir in T: %.2f'%(np.linalg.norm(T.T@U[:,i]),np.linalg.norm(T.T@Vt_[i])))
# L0H3 output vs L0H2 output overlap
print('L0H3 out vs L0H2 out angles', np.linalg.svd(U3[:,:4].T@np.linalg.svd(o@v)[0][:,:40],compute_uv=False).round(2))
```
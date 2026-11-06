```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
def QKl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return (W[f'W_q.{l}'][s]*w).T@(W[f'W_k.{l}'][s]*w)
# L3H3 OV output: spectrum, and its overlap with clean W_proj.3 logit dirs
OV=OVl(3,3)
print('L3H3 OV sv', np.linalg.svd(OV,compute_uv=False)[:40])
U,s,_=np.linalg.svd(W['W_proj.3'])
for k in range(30):
    u=U[:,k]
    print(k, f'{s[k]:.2f}', 'L3H3 write %.3f'%(np.linalg.norm(u@OV)/np.linalg.norm(OV)), ' read-by-nothing? L3 heads Q/K/V read of this dir:', end=' ')
    w3=W['ln1_w.3']
    print('%.3f'%(np.linalg.norm(W['W_v.3']@(w3*u))/np.linalg.norm(W['W_v.3']*w3)*np.sqrt(384)), '%.3f'%(np.linalg.norm(W['W_fc.3']@(W['ln2_w.3']*u))/np.linalg.norm(W['W_fc.3']*W['ln2_w.3'])*np.sqrt(384)))
```
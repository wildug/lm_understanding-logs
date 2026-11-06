```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
def OVl(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*w[None,:])
U,s,_=np.linalg.svd(W['W_proj.3'])
one=np.ones(384)/np.sqrt(384)
heads=[OVl(3,j) for j in range(6)]
print('idx sv  cos1  kurt topcoord | head write share (norm of U_k^T OV / |OV|) for H0..H5 | other-layer proj frac')
for k in range(34):
    u=U[:,k]
    kur=(u**4).sum()*384
    hw=[np.linalg.norm(u@h)/np.linalg.norm(h) for h in heads]
    pw=[np.linalg.norm(u@W[f'W_proj.{l}'])/np.linalg.norm(W[f'W_proj.{l}']) for l in [0,1,2]]
    print(f'{k:2d} {s[k]:6.2f} {u@one:+.2f} {kur:5.1f} {np.argmax(np.abs(u)):3d} |', np.array(hw), '|', np.array(pw))
print('random dir expected share ~ %.3f'%(1/np.sqrt(384)))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wfc=W['W_fc.0']*W['ln2_w.0']
for frac in [0.05,0.1,0.2]:
    outs=[]
    for j in range(6):
        q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
        r=int((s>frac*s[0]).sum()); outs.append(u[:,:r])
    O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
    Qc=np.eye(384)-O@O.T
    s_c=np.linalg.svd(Wfc@Qc,compute_uv=False)
    print(f"frac {frac}: removed {O.shape[1]} dims; sv:", s_c[:40])
    print("   ratios s[i+1]/s[i]:", (s_c[1:40]/s_c[:39]).round(2))
# Using raw W_o column spaces (all 64 dims per head) for heads 0 and 3 
outs=[np.linalg.svd(W['W_o.0'][:,j*hd:(j+1)*hd])[0][:,:64] for j in [0,3]]
q,k,v,o=H(0,5)
outs += [np.linalg.svd(H(0,j)[3]@H(0,j)[2])[0][:,:3] for j in [1,2,4,5]]
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
s_c=np.linalg.svd(Wfc@(np.eye(384)-O@O.T),compute_uv=False)
print("removing full W_o col spaces of H0,H3 (",O.shape[1],"dims):", s_c[:40])
```
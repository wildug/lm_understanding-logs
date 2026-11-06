```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
outs=[]
for j in range(6):
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
    r=int((s>0.1*s[0]).sum()); r=min(r,40); outs.append(u[:,:r]); print("head",j,"output rank used",r)
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
print("attn-out subspace dim", O.shape[1])
Qc=np.eye(384)-O@O.T
Wfc=W['W_fc.0']*W['ln2_w.0']
s_all=np.linalg.svd(Wfc,compute_uv=False)
s_c=np.linalg.svd(Wfc@Qc,compute_uv=False)
s_o=np.linalg.svd(Wfc@O,compute_uv=False)
print("Wfc full sv:", s_all[:50])
print("Wfc on complement of attn outputs:", s_c[:60])
print("Wfc on attn-output subspace:", s_o[:40])
# also stacked QKV of layer 0 on complement
S=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])*W['ln1_w.0']
print("L0 QKV sv:", np.linalg.svd(S,compute_uv=False)[:60])
```
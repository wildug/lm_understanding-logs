```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wfc=W['W_fc.0']*W['ln2_w.0']
q3,k3,v3,o3=H(0,3)
T=np.linalg.svd(o3@v3)[2][:24].T
T0=np.linalg.svd(H(0,0)[3]@H(0,0)[2])[2][:24].T
# alternative: token space from layer-0 V of H0 and H3 combined (input side), 
for frac in [0.3,0.2,0.1]:
    outs=[]
    for j in range(6):
        q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
        r=int((s>frac*s[0]).sum()); outs.append(u[:,:r])
    O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
    Qc=np.eye(384)-O@O.T
    u,s,vt=np.linalg.svd(Wfc@Qc)
    ov=[np.linalg.norm(T.T@vt[i]) for i in range(32)]
    ov0=[np.linalg.norm(T0.T@vt[i]) for i in range(32)]
    print(f"frac {frac} removed {O.shape[1]}")
    print("  sv  ", s[:32].round(1))
    print("  inT ", np.array(ov).round(2))
    print("  inT0", np.array(ov0).round(2))
# Also: no removal at all
u,s,vt=np.linalg.svd(Wfc)
print("no removal sv", s[:34].round(1))
print("  inT ", np.array([np.linalg.norm(T.T@vt[i]) for i in range(34)]).round(2))
```
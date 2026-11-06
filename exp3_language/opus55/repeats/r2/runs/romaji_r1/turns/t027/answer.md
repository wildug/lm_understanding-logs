```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
def H(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wfc=W['W_fc.0']*W['ln2_w.0']
outs=[]
for j in range(6):
    q,k,v,o=H(0,j); u,s,vt=np.linalg.svd(o@v)
    r=int((s>0.05*s[0]).sum()); outs.append(u[:,:r])
O=np.linalg.svd(np.hstack(outs),full_matrices=False)[0]
Qc=np.eye(384)-O@O.T
u,s,vt=np.linalg.svd(Wfc@Qc)
F=vt[:40].T   # input directions
q3,k3,v3,o3=H(0,3); uq,sq,vq=np.linalg.svd(q3.T@k3)
P=np.linalg.qr(np.hstack([uq[:,:16],vq[:16].T]))[0]
T=np.linalg.svd(o3@v3)[2][:24].T
T0=np.linalg.svd(H(0,0)[3]@H(0,0)[2])[2][:24].T
S=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])*W['ln1_w.0']
X0=np.linalg.svd(S)[2][:100].T   # layer-0 input space (top 100)
# note: W_fc uses ln2 normalization: same residual coordinates (x-mu)/sigma; directions comparable
for i in range(34):
    f=F[:,i]
    print(i, f"sv {s[i]:.2f}  inP {np.linalg.norm(P.T@f):.2f} inT(OV3) {np.linalg.norm(T.T@f):.2f} inT0 {np.linalg.norm(T0.T@f):.2f} inX0(100) {np.linalg.norm(X0.T@f):.2f}")
print("baselines: P", np.sqrt(32/384).round(2), "T", np.sqrt(24/384).round(2), "X0", np.sqrt(100/384).round(2))
```
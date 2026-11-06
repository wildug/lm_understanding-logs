```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=False):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def proj_out(M,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]; return M-(M@B)@B.T
H=[head(0,j,True) for j in range(6)]
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),30)
Pi=rowsp(H[5][2],2)
A=np.vstack([m for j in range(6) for m in H[j][:3]])
A_r=proj_out(A,[P,Pi])
sA=np.linalg.svd(A_r,compute_uv=False); print("L0 attn inputs minus P,Pi sv:",sA[:40])
Fc=W['W_fc.0']*W['ln2_w.0']
for rA in [26,30,35]:
    c=np.linalg.svd(rowsp(A_r,rA).T@rowsp(Fc,40),compute_uv=False)
    print(f"rA={rA} vs MLP0(40):",c)
```
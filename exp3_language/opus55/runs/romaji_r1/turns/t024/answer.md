```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
H=[head(0,j) for j in range(6)]
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),30)
# attention-0 output space (where L0 heads write)
Oatt=colsp(W['W_o.0'],0) if False else None
OVs=np.hstack([H[j][3]@H[j][2] for j in range(6)])
Oall=colsp(OVs,60)
print("P vs Oall overlap", np.linalg.svd(P.T@Oall,compute_uv=False)[:5])
Fc=W['W_fc.0']*W['ln2_w.0']
def proj_out(M,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]
    return M-(M@B)@B.T
Fc_r=proj_out(Fc,[P,Oall])
print("MLP0 sv after removing P (30) and L0-attn outputs (60):",np.linalg.svd(Fc_r,compute_uv=False)[:45])
print("MLP0 sv raw:",np.linalg.svd(Fc,compute_uv=False)[:45])
V=np.vstack([head(0,3,False)[2],head(0,0,False)[2]])
V_r=proj_out(V,[P])
print("V0+V3 raw after removing P:",np.linalg.svd(V_r,compute_uv=False)[:40])
# principal angles between MLP0 token-ish space and V token space
A=rowsp(Fc_r,30); B=rowsp(V_r,30)
print("angles:",np.linalg.svd(A.T@B,compute_uv=False))
```
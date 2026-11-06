```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
def proj_out(M,Bs):
    B=np.linalg.qr(np.hstack(Bs))[0]; return M-(M@B)@B.T
H=[head(0,j) for j in range(6)]
Fc=W['W_fc.0']*W['ln2_w.0']
for rP,rO in [(16,30),(24,40),(30,60),(30,80),(40,100)]:
    P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),rP)
    O=colsp(np.hstack([H[j][3]@H[j][2] for j in range(6)]),rO)
    s=np.linalg.svd(proj_out(Fc,[P,O]),compute_uv=False)
    print(f"rP {rP} rO {rO}:",s[:34], "ratios", (s[1:34]/s[:33]).round(2)[18:30])
```
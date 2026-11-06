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
    if not Bs: return M
    B=np.linalg.qr(np.hstack(Bs))[0]; return M-(M@B)@B.T
H=[head(0,j) for j in range(6)]
P=rowsp(np.vstack([H[3][0],H[3][1],H[0][0],H[0][1]]),30)
Oall=colsp(np.hstack([H[j][3]@H[j][2] for j in range(6)]),60)
Fc=W['W_fc.0']*W['ln2_w.0']
V=np.vstack([head(0,3,False)[2],head(0,0,False)[2]])
for remF,remV,rF,rV in [([],[],40,30),([],[],50,35),([P],[P],40,30),([P,Oall],[P],35,28),([Oall],[],40,30),([P,Oall],[P],45,35)]:
    A=rowsp(proj_out(Fc,remF),rF); B=rowsp(proj_out(V,remV),rV)
    c=np.linalg.svd(A.T@B,compute_uv=False)
    print(f"remF {len(remF)} remV {len(remV)} rF {rF} rV {rV}: cosines",c)
# Other token readers: L3H3 V and Q, L1 V (all heads)
def reader(M,r): return rowsp(M,r)
B=rowsp(proj_out(V,[P]),30)
for nm,M in [('L3H3 V',head(3,3)[2]),('L3H3 Q',head(3,3)[0]),('L1 V all',W['W_v.1']*W['ln1_w.1']),('MLP1',W['W_fc.1']*W['ln2_w.1'])]:
    A=rowsp(M,min(60,M.shape[0]))
    print(nm,"cos with V0+V3 token space (30):",np.linalg.svd(A.T@B,compute_uv=False))
```
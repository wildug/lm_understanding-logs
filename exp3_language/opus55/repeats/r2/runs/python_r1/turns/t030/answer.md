```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
def ov(l,j): return W[f'W_o.{l}'][:,j*hd:(j+1)*hd]@rd('W_v',l,j)
def insp(M,k): return np.linalg.svd(M,full_matrices=False)[2][:k].T
P=insp(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5),rd('W_v',0,4)]),20)
T=insp(np.vstack([rd('W_v',0,j) for j in [1,2,3,5]]),27)
T=np.linalg.qr(T-P@(P.T@T))[0]
X=T@np.linalg.svd((rd('W_q',0,0).T@rd('W_k',0,0))@T,full_matrices=False)[2][0]
fc=W['W_fc.0']*W['ln2_w.0']
rng=np.random.default_rng(0)
for nm,M in [('cur',np.eye(384)),('prev1',ov(0,1)),('prev5',ov(0,5)),('off3',ov(0,3)),('self2',ov(0,2))]:
    MT=M@T
    gX=np.linalg.norm(fc@(M@X)); 
    # baseline: random unit dirs in T
    R=T@np.linalg.qr(rng.normal(size=(27,27)))[0]
    gR=np.array([np.linalg.norm(fc@(M@R[:,k])) for k in range(27)])
    s=np.linalg.svd(fc@MT,compute_uv=False)
    print(f'{nm}: fc gain on X {gX:.2f}, random token dirs mean {gR.mean():.2f} max {gR.max():.2f}; top sv of fc@path {s[0]:.2f} {s[1]:.2f} {s[2]:.2f}')
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
g=W['ln1_w.0']
def rows(name,l,j,r):
    s=slice(j*hd,(j+1)*hd)
    M=W[f'{name}.{l}'][s]*W[f'ln1_w.{l}']
    U,S,Vt=np.linalg.svd(M); return Vt[:r].T, S[:r]
def pa(A,B):
    return np.linalg.svd(A.T@B,compute_uv=False)
r=20
Q3,_=rows('W_q',0,3,r); K3,_=rows('W_k',0,3,r); V3,_=rows('W_v',0,3,r); V0,_=rows('W_v',0,0,r); Q0,_=rows('W_q',0,0,r); K0,_=rows('W_k',0,0,r)
rnd=np.linalg.qr(np.random.default_rng(1).normal(size=(384,r)))[0]
print("random baseline", pa(Q3,rnd)[:10])
print("Q3 vs K3", pa(Q3,K3)[:20])
print("Q3 vs V3", pa(Q3,V3)[:20])
print("K3 vs V3", pa(K3,V3)[:20])
print("V0 vs V3", pa(V0,V3)[:20])
print("Q0 vs Q3", pa(Q0,Q3)[:20])
print("K0 vs K3", pa(K0,K3)[:20])
print("K0 vs V3", pa(K0,V3)[:20])
# MLP0 input
F=W['W_fc.0']*W['ln2_w.0']; U,S,Vt=np.linalg.svd(F); Fs=Vt[:r].T
print("fc0 top vs V3",pa(Fs,V3)[:20]); print("fc0 top vs Q3",pa(Fs,Q3)[:20])
```
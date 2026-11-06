```python
import numpy as np
hd=64
w0=W['ln1_w.0']
def OV(l,h):
    s=slice(h*hd,(h+1)*hd); return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*W[f'ln1_w.{l}'])
def QKm(l,h):
    s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*w),(W[f'W_k.{l}'][s]*w)
def sub(M,k):
    U,S,Vt=np.linalg.svd(M); return Vt[:k].T
s2=slice(128,192)
P=np.linalg.svd(np.hstack([sub(W['W_q.0'][s2]*w0,24),sub(W['W_k.0'][s2]*w0,24)]))[0][:,:24]
T=sub(OV(0,2),20)
O2out=np.linalg.svd(OV(0,2))[0][:,:20]
Uu=np.linalg.svd(np.hstack([np.linalg.svd(OV(0,h))[0][:,:2] for h in [0,1,4,5]]))[0][:,:3]
def frac(R,B):  # fraction of reader energy in subspace B
    return np.linalg.norm(R@B)**2/np.linalg.norm(R)**2/(B.shape[1]/384)
for l in range(1,4):
    for h in range(6):
        s=slice(h*hd,(h+1)*hd); w=W[f'ln1_w.{l}']
        Q=W[f'W_q.{l}'][s]*w;K=W[f'W_k.{l}'][s]*w;V=W[f'W_v.{l}'][s]*w
        out=[]
        for nm,R in [('q',Q),('k',K),('v',V)]:
            out.append(nm+':'+' '.join(f'{frac(R,B):.1f}' for B in [P,T,O2out,Uu]))
        print(l,h,'  [P T O2 u] ',' | '.join(out))
```
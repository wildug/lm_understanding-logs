```python
import numpy as np
hd=64
np.set_printoptions(linewidth=220, precision=2, suppress=True)
def hm(l,j):
    s=slice(j*hd,(j+1)*hd); w1=W[f'ln1_w.{l}']
    Wq=W[f'W_q.{l}'][s]*w1; Wk=W[f'W_k.{l}'][s]*w1; Wv=W[f'W_v.{l}'][s]*w1; Wo=W[f'W_o.{l}'][:,s]
    return Wq,Wk,Wv,Wo
def orth(M,k): U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k]
OV0={j:hm(0,j)[3]@hm(0,j)[2] for j in range(6)}
T=orth(np.concatenate([OV0[1]/np.linalg.norm(OV0[1]),OV0[5]/np.linalg.norm(OV0[5])]),22)
# special direction t*: average of normalized L1 bias T-parts
b1=W['ln1_b.1']; ts=0
for j in range(6):
    s=slice(j*hd,(j+1)*hd); Wq,Wk,_,_=hm(1,j); c=T@(Wk.T@(W['W_q.1'][s]@b1)); ts=ts+c/np.linalg.norm(c)
ts/=np.linalg.norm(ts)
for (l,j) in [(3,5),(3,1),(2,1),(1,1),(1,3),(2,2)]:
    Wq,Wk,_,_=hm(l,j); QK=Wq.T@Wk*384/8
    M=T@QK@T.T; S=(M+M.T)/2
    e,V=np.linalg.eigh(S)
    o=np.argsort(-abs(e))
    print(f'L{l}H{j} dup sym eigs', e[o][:10], ' overlap of top-3 eigvecs with t*:', np.round([V[:,o[i]]@ts for i in range(3)],2), ' t*^T M t* = %.1f, trace/22 = %.1f'%(ts@M@ts, np.trace(M)/22))
    Mi=T@QK@OV0[5]@T.T
    print(f'     induction M: t*Mt* = {ts@Mi@ts:.2f}, trace/22 = {np.trace(Mi)/22:.2f}')
```
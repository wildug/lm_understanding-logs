```python
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
fn=np.linalg.norm
def hd(l,j):
    w=W[f'ln1_w.{l}']; s=slice(64*j,64*j+64)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
_,_,vt=np.linalg.svd(hd(0,4)[2]); P=vt[:2].T
_,_,vt1=np.linalg.svd(hd(0,1)[2]); T=vt1[:27].T
_,_,vt5=np.linalg.svd(hd(0,5)[2]); T5=vt5[:24].T
print('T vs T5 overlap (per T5 dim) %.2f'%(fn(T.T@T5)**2/24))
for j in range(6):
    Wq,Wk,Wv,Wo=hd(0,j); OV=Wo@Wv
    u,s,vt=np.linalg.svd(OV); k=20 if j in (1,5,2) else 2
    O=u[:,:k]
    tr=np.trace(T.T@OV@T); trabs=np.abs(np.linalg.eigvals(T.T@OV@T)).sum()
    print(f'L0H{j}: out-space(k={k}) in T: {fn(T.T@O)**2/k:.2f}, in P: {fn(P.T@O)**2/k:.2f}; trace(T^T OV T)/sum|eig| = {tr/trabs:.2f}; |T^T OV T|/|OV| = {fn(T.T@OV@T)/fn(OV):.2f}')
# Also: later layers - how do heads' OV act on T (sign) and P
for l in range(1,4):
    line=f'L{l}:'
    for j in range(6):
        Wq,Wk,Wv,Wo=hd(l,j); OV=Wo@Wv
        M=T.T@OV@T; ev=np.linalg.eigvals(M)
        u,s,vt=np.linalg.svd(OV); O=u[:,:16]
        _,_,vv=np.linalg.svd(Wv); V=vv[:16].T
        line+=f' H{j}[T-OVpos {ev.real.sum()/abs(ev).sum():.2f} |TOVT|/|OV| {fn(M)/fn(OV):.2f} outinT {fn(T.T@O)**2/16:.2f} V-inT {fn(T.T@V)**2/16:.2f} V-out-ov {fn(O.T@V)**2/16:.2f}]'
    print(line)
# MLP layer: does MLP write into T?  and residual-basis "copying" of MLPs
for l in range(4):
    Wfc=W[f'W_fc.{l}']*W[f'ln2_w.{l}']; Wp=W[f'W_proj.{l}']
    u,s,vt=np.linalg.svd(Wp); O=u[:,:32]
    print(f'MLP{l} out(top32) in T {fn(T.T@O)**2/32:.2f} (rand {27/384:.2f}); fc reads T ratio {(fn(Wfc@T)**2/fn(Wfc)**2)/(27/384):.2f}')
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
Wq3,Wk3,Wv3,Wo3=hp(0,3)
_,_,Vt=np.linalg.svd(Wv3); T=Vt[:20].T
_,_,Vt=np.linalg.svd(np.vstack([Wq3,Wk3])); Ps=Vt[:18].T
Mv=np.zeros((384,6)); 
for i,d in enumerate([21,99,58,39,184,383]): Mv[d,i]=1
for l in range(1,4):
    lb=W[f'ln1_b.{l}']
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j)
        B=Wq.T@Wk/8; tot=np.linalg.norm(B)**2
        e=lambda a,b: np.linalg.norm(a.T@B@b)**2/tot
        qc=W[f'W_q.{l}'][j*hd:(j+1)*hd]@lb   # constant query part from ln bias
        kb=(qc@Wk)/8   # key-bias direction over residual (z coords)
        idx=np.argsort(-np.abs(kb))[:6]
        # phases in Pos x Pos
        R=Ps.T@B@Ps; ev=np.linalg.eigvals(R); ev=ev[np.argsort(-np.abs(ev))][:6]
        print(f'L{l}H{j} TT {e(T,T):.2f} PP {e(Ps,Ps):.2f} TP {e(T,Ps):.2f} PT {e(Ps,T):.2f} *M {e(np.eye(384),Mv):.2f} M* {e(Mv,np.eye(384)):.2f} | |qc|={np.linalg.norm(qc):.2f} keybias top {[(int(i),round(float(kb[i]),2)) for i in idx]} | PP eig '+' '.join(f'{abs(x):.3f}/{np.degrees(np.angle(x)):.0f}' for x in ev))
```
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
vecs={}
for l in range(4):
    b=W[f'ln1_b.{l}']
    for j in range(6):
        s=slice(j*hd,(j+1)*hd); Wq,Wk,_,_=hm(l,j)
        c=Wk.T@(W[f'W_q.{l}'][s]@b)/8
        vecs[f'L{l}H{j}c']=T@c
# L0H0 key direction T-part
for j in [0,2,3]:
    Wq,Wk,_,_=hm(0,j); U_,S_,Vt_=np.linalg.svd(Wq.T@Wk)
    vecs[f'L0H{j}k0']=T@Vt_[0]; vecs[f'L0H{j}k1']=T@Vt_[1]
names=[n for n in vecs if not n.startswith('L3')]
Mx=np.array([vecs[n]/np.linalg.norm(vecs[n]) for n in names])
C=Mx@Mx.T
print(names)
print(C)
```
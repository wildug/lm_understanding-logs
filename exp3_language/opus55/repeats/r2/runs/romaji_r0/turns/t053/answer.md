```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def outsp(M,k):
    U,_,_=np.linalg.svd(M,full_matrices=False); return U[:,:k]
mass=[21,99,58,39,184,383]
Mv=np.zeros((384,6))
for i,d in enumerate(mass): Mv[d,i]=1
_,_,vt=np.linalg.svd(np.vstack([hp(0,3)[0],hp(0,3)[1]])); Pos=vt[:20].T
spaces={'pos':Pos,'L0H3o':outsp(hp(0,3)[3]@hp(0,3)[2],20),'MLP0':outsp(W['W_proj.0'],40),'L1o':outsp(W['W_o.1'],40),'MLP1':outsp(W['W_proj.1'],40),'L2o':outsp(W['W_o.2'],40),'MLP2':outsp(W['W_proj.2'],40),'mass':Mv}
for l in [2,3]:
    for j in range(H):
        Wq,Wk,_,_=hp(l,j); B=Wq.T@Wk/8; tot=np.linalg.norm(B)**2
        q=' '.join(f'{n}:{np.linalg.norm(S.T@B)**2/tot:.2f}' for n,S in spaces.items())
        k=' '.join(f'{n}:{np.linalg.norm(B@S)**2/tot:.2f}' for n,S in spaces.items())
        print(f'L{l}H{j} |B|={np.sqrt(tot):.2f} Q[{q}]\n        K[{k}]')
```
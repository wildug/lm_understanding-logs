```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def outsp(M,k):
    U,S,_=np.linalg.svd(M,full_matrices=False); return U[:,:k]
mass=[21,99,58,39,184,383]
Mv=np.zeros((384,6))
for i,d in enumerate(mass): Mv[d,i]=1
OV03=hp(0,3)[3]@hp(0,3)[2]; OV00=hp(0,0)[3]@hp(0,0)[2]
spaces={'L0H3out':outsp(OV03,20),'L0H0out':outsp(OV00,10),'MLP0out':outsp(W['W_proj.0'],40),'massive':Mv}
# token/pos subspaces at input
_,_,vt=np.linalg.svd(hp(0,3)[2]); spaces['tok(L0H3 Vin)']=vt[:20].T
_,_,vt=np.linalg.svd(np.vstack([hp(0,3)[0],hp(0,3)[1]])); spaces['pos']=vt[:20].T
for l in [1,2,3]:
    for nm in ['L1out','L2out']:
        pass
    for j in range(H):
        Wq,Wk,_,_=hp(l,j); B=Wq.T@Wk/8; tot=np.linalg.norm(B)**2
        qs=' '.join(f'{n}:{np.linalg.norm(S.T@B)**2/tot:.2f}' for n,S in spaces.items())
        ks=' '.join(f'{n}:{np.linalg.norm(B@S)**2/tot:.2f}' for n,S in spaces.items())
        print(f'L{l}H{j} Q-side [{qs}]')
        print(f'      K-side [{ks}]')
```
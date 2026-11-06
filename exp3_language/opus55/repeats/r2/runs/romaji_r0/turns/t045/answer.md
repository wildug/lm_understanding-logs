```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rawL0=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
_,sa,vta=np.linalg.svd(rawL0)
print('raw L0 qkv sv', sa[:80].round(2))
score=np.zeros(384)
for l in range(1,4): score+=np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
S=np.argsort(-score)[:10]
A=W['W_proj.3'].copy(); A[S]=0
Ua,Sa,_=np.linalg.svd(A,full_matrices=False); R=Ua[:,:40]
Wq,Wk,Wv,Wo=hp(3,3)
B=Wo@Wv; B[S]=0
U,Sc,Vt=np.linalg.svd(R.T@B)
Vin=Vt[:23].T
print('copy sv',Sc[:26].round(2))
for k in [30,40,50,60,80,100]:
    c=np.linalg.svd(vta[:k]@Vin,compute_uv=False)
    print(k,'Vin in L0 read top-k: cos',c.round(2))
# Also raw-token check using L3H3 Wv in raw coords (no ln fold): 
```
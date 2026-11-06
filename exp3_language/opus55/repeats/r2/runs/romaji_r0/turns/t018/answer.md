```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
mass=[21,99,58,39,184,383,5,219]
A=W['W_proj.3'].copy(); A[mass]=0
Ur,Sr,_=np.linalg.svd(A,full_matrices=False)
R=Ur[:,:40]
print('proj3 sv', Sr[:32].round(1))
H=6;hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
rows=[]
for l in range(4):
    for j in range(H):
        Wq,Wk,Wv,Wo=hp(l,j); OV=Wo@Wv
        rows.append((f'L{l}H{j}',np.linalg.norm(R.T@OV,axis=1)))
for l in range(3):
    rows.append((f'MLP{l}',np.linalg.norm(R.T@W[f'W_proj.{l}'],axis=1)/10))
print('norm of writes into each readout sv direction (cols = proj3 sv index 0..39)')
for n,r in rows: print(f'{n:6}', r[:32].round(2))
```
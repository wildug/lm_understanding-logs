```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
Up,Sp,_=np.linalg.svd(W['W_proj.3'],full_matrices=False)
mass=[21,99,58,39,184,383,5,219]
print('massive-dim energy in each proj3 left sv:')
print(np.array([np.sum(Up[mass,i]**2) for i in range(34)]).round(2))
print('top coords of first 6:')
for i in range(8):
    idx=np.argsort(-np.abs(Up[:,i]))[:5]; print(i, Sp[i].round(1), [(int(a),round(float(Up[a,i]),2)) for a in idx])
# remove massive dims and recompute spectrum
A=W['W_proj.3'].copy(); A[mass]=0
print('proj3 w/o massive', np.linalg.svd(A,compute_uv=False)[:36].round(1))
s=slice(3*64,4*64); B=W['W_o.3'][:,s].copy(); B[mass]=0
UpA,SpA,_=np.linalg.svd(A,full_matrices=False)
for k in [24,26,28,32,40]:
    print('L3H3 Wo in proj3(nomass) top',k, np.linalg.svd(UpA[:,:k].T@B,compute_uv=False)[:30].round(2))
```
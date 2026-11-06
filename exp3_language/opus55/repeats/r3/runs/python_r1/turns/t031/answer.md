```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False); R=U[:,1:28]; R0=U[:,0:28]
for (l,g) in [(3,1),(3,5),(2,1),(3,0),(3,3)]:
    q,k,v,o=hm[(l,g)]
    print(f'L{l}H{g} R^T OV sv', np.linalg.svd(R.T@o@v,compute_uv=False).round(2))
# V-input of L0H1 & L0H5 combined (token transport) 
for j in [1,5,2]:
    q,k,v,o=hm[(0,j)]
    print(f'L0H{j} Wv sv (input side)', np.linalg.svd(v,compute_uv=False)[:36].round(3))
st=np.vstack([hm[(0,1)][2],hm[(0,5)][2],hm[(0,2)][2]])
print('stacked V of L0H1,5,2', np.linalg.svd(st,compute_uv=False)[:40].round(3))
```
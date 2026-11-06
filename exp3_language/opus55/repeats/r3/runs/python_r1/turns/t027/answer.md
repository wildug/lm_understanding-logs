```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False); R=U[:,1:28]
C={}
for l in [2,3]:
    for g in range(6):
        q,k,v,o=hm[(l,g)]; C[(l,g)]=R.T@o@v
keys=list(C.keys())
print('cosine between R-projected OV maps')
for a in keys:
    print(a, ' '.join(f'{np.sum(C[a]*C[b])/np.linalg.norm(C[a])/np.linalg.norm(C[b]):+.2f}' for b in keys), f'|R-part|={np.linalg.norm(C[a]):.1f}')
```
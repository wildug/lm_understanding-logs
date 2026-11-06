```python
import numpy as np
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
print(S[:40].round(2))
# overlap of other writers with top-k subspace of proj3
for name in ['W_o.3','W_proj.2','W_o.2','W_proj.1','W_proj.0']:
    M=W[name]
    tot=np.linalg.norm(M)**2
    res=[]
    for k in [10,20,25,27,28,30,32,40]:
        P=U[:,:k]
        res.append(round(float(np.linalg.norm(P.T@M)**2/tot),3))
    print(name,res)
```
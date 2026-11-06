```python
import numpy as np
np.set_printoptions(linewidth=200)
U,S,Vt=np.linalg.svd(W['W_proj.3'])
L=U[:,1:28]
for nm in ['W_proj.0','W_proj.1','W_proj.2','W_proj.3','W_o.0','W_o.1','W_o.2','W_o.3']:
    M=W[nm]; s=np.linalg.svd(L.T@M,compute_uv=False)
    print(nm,'frac in L %.3f'%(np.sum(s**2)/np.linalg.norm(M)**2),'sv',np.round(s[:27],1))
# top logit-space directions of each writer: compare alignment with each other (are dominant directions shared?)
dirs={}
for nm in ['W_proj.0','W_proj.1','W_proj.2','W_proj.3']:
    u,s,vt=np.linalg.svd(L.T@W[nm]); dirs[nm]=u[:,:3]
names=list(dirs)
for a in names:
    print(a,' '.join(f'{np.abs(dirs[a][:,0]@dirs[b][:,0]):.2f}' for b in names))
```
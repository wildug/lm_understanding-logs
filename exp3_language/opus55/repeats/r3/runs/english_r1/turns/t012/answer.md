```python
import numpy as np
np.set_printoptions(linewidth=200)
G=W['W_proj.3']
U,S,Vt=np.linalg.svd(G)
outl=[222,72,78,360,103,254,25,302,249,292,226,307,136]
for k in range(34):
    u=U[:,k]; i=np.argsort(-np.abs(u))[:4]
    print(k,'sv %.1f'%S[k],'top dims',i,np.round(u[i],2),'mass on outlier dims %.2f'%np.sum(u[outl]**2), 'max|u| %.2f'%np.abs(u).max())
# how many directions does the last layer's writing (attn+mlp) share with earlier layer's writing?
for nm in ['W_proj.2','W_proj.1','W_o.3']:
    M=W[nm]; s=np.linalg.svd(U[:,:30].T@M,compute_uv=False)
    print(nm,'energy in proj3 top30 subspace: %.3f (random %.3f)'%(np.sum(s**2)/np.linalg.norm(M)**2,30/384))
```
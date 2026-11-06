```python
import numpy as np
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
for i in [0,1,22,23,24,25,26,27,28,29,30,31]:
    u=U[:,i]; o=np.argsort(-np.abs(u))[:6]
    print('dir',i,'sv',round(S[i],2),'top coords',list(o),np.round(u[o],2),'part',round(float(1/np.sum(u**4)),1))
X=(U[:,:31].T@W['W_proj.3'])
for i in [0,24,28,29,30]:
    r=X[i]; o=np.argsort(-np.abs(r))[:8]
    print('dir',i,'top neuron outputs',np.round(r[o],2),' total norm',round(float(np.linalg.norm(r)),2))
```
```python
import numpy as np
U,S,Vt=np.linalg.svd(W['W_proj.3'],full_matrices=False)
one=np.ones(384)/np.sqrt(384)
for i in range(34):
    u=U[:,i]
    print(i, round(S[i],2), 'ones', round(float(u@one),3), 'maxabs', round(float(np.abs(u).max()),3), 'argmax', int(np.abs(u).argmax()), 'kurt', round(float((u**4).sum()*384),2))
```
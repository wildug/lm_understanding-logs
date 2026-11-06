```python
import numpy as np
sig=0.02*0.86
edge=sig*(8+np.sqrt(384))
print('MP edge',edge)
for j in range(6):
    for nm in ['W_v','W_q','W_k']:
        s=np.linalg.svd(W[f'{nm}.0'][64*j:64*j+64],compute_uv=False)
        print(nm,j,'n>edge*1.2:',int((s>edge*1.2).sum()),'n>edge*1.5',int((s>edge*1.5).sum()),np.round(s[:40],2) if nm=='W_v' else '')
s=np.linalg.svd(W['W_fc.0'],compute_uv=False)
edgefc=sig*(np.sqrt(1536)+np.sqrt(384)); print('fc edge',edgefc,'count >1.2edge',int((s>1.2*edgefc).sum()), np.round(s[:60],2))
```
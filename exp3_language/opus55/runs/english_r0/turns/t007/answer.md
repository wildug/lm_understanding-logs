```python
import numpy as np
w=W['ln1_w.0']; b=W['ln1_b.0']
idx=np.argsort(-w)
print('ln1_w.0 top 60 dims',idx[:60])
print(np.round(w[idx[:60]],2))
print('count >0.5',(w>0.5).sum(),'>0.3',(w>0.3).sum(),'<0.05',(w<0.05).sum())
for nm in ['ln2_w.0','ln1_w.1','ln2_w.1','ln1_w.2','ln1_w.3','ln2_w.3']:
    v=W[nm]; print(nm,'corr with ln1_w.0',round(float(np.corrcoef(v,w)[0,1]),2), 'top dims',np.argsort(-v)[:15], np.round(np.sort(v)[-5:],2), 'min',np.round(np.sort(v)[:5],2))
```
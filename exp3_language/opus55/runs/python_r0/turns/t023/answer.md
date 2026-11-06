```python
import numpy as np
for l in range(4):
    Wf=W[f'W_fc.{l}']*W[f'ln2_w.{l}']; Wp=W[f'W_proj.{l}']
    rn=np.linalg.norm(Wf,axis=1); cn=np.linalg.norm(Wp,axis=0)
    print(l,'fc row norm quantiles',np.round(np.quantile(rn,[0.05,0.25,0.5,0.75,0.95]),2),' proj col norm q',np.round(np.quantile(cn,[0.05,0.25,0.5,0.75,0.95]),2),
          ' frac fc<0.6: %.2f'%(rn<0.6).mean(),' frac proj<0.3: %.2f'%(cn<0.3).mean(), 'hist fc',np.histogram(rn,bins=10)[0])
```
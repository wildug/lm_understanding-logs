```python
import numpy as np
for k in sorted(W.keys()):
    print(k, W[k].shape, W[k].dtype, float(np.abs(W[k]).mean()), float(W[k].std()))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(l,nm,'mean %.3f std %.3f min %.3f max %.3f'%(a.mean(),a.std(),a.min(),a.max()), 'top idx', np.argsort(-np.abs(a))[:8])
```
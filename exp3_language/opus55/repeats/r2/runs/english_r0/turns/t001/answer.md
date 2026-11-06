```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, 'mean %.4f std %.4f absmax %.4f' % (a.mean(), a.std(), np.abs(a).max()))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a = W[f'{nm}.{l}']
        print(nm, l, np.percentile(a,[0,5,25,50,75,95,100]))
```
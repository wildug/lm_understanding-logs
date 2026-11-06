```python
import numpy as np
for k in sorted(W.keys()):
    a=W[k]
    print(k, a.shape, a.dtype, 'mean %.4f std %.4f absmax %.4f'%(a.mean(), a.std(), np.abs(a).max()))
```
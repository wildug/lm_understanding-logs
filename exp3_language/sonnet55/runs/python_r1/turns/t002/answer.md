<invoke name="python">
</invoke>
```python
import numpy as np
for k in sorted(W.keys()):
    print(k, W[k].shape, round(float(np.linalg.norm(W[k])),3), round(float(W[k].mean()),5), round(float(W[k].std()),5))
```
```python
import numpy as np
for k in sorted(W.keys()):
    print(k, W[k].shape, float(np.linalg.norm(W[k])), float(W[k].mean()), float(W[k].std()))
</br>
```
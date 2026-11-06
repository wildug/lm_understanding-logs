I'll start with basic statistics of the weights.

```python
import numpy as np
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, "mean %.4f std %.4f absmax %.3f fro %.2f" % (a.mean(), a.std(), np.abs(a).max(), np.linalg.norm(a)))
```
I'll start by checking the shapes and scales of the available weights.

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=150)
keys = sorted(W.keys())
print(len(keys))
for k in keys:
    a = np.asarray(W[k], dtype=np.float64)
    print(f"{k:14s} {str(a.shape):14s} std={a.std():.4f} absmax={np.abs(a).max():.3f} fro={np.linalg.norm(a):.2f}")
```
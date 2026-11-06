```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(sorted(W.keys())[:60])
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, "mean %.4f std %.4f absmax %.3f fro %.2f" % (a.mean(), a.std(), np.abs(a).max(), np.linalg.norm(a)))
EOF = None
</parameter>
```

Wait, I need to send only the code block. Here it is:

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
print(sorted(W.keys()))
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, "mean %.4f std %.4f absmax %.3f fro %.2f" % (a.mean(), a.std(), np.abs(a).max(), np.linalg.norm(a)))
```
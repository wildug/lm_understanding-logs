
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
print(len(W))
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, float(a.std()), float(np.abs(a).mean()))
```

Wait, I must reply with exactly one code block and nothing else.


<invoke name="x">
</invoke>
```python
import numpy as np
print(len(W))
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, round(float(a.std()),5), round(float(np.abs(a).mean()),5))
```
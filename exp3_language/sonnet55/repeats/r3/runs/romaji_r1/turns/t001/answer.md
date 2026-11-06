
<invoke name="bash_placeholder">
</invoke>
```python
import numpy as np
print(len(W), [k for k in W.keys()][:12])
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a=W[f'{nm}.{l}']
        print(l,nm,round(float(a.mean()),3),round(float(a.std()),3),round(float(a.min()),3),round(float(a.max()),3))
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        a=W[f'{nm}.{l}']
        print(l,nm,a.shape,'std',round(float(a.std()),4),'fro',round(float(np.linalg.norm(a)),2))
```
```python
import numpy as np
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
for j in [1,5,2,3]:
    s=np.linalg.svd(rd('W_v',0,j),compute_uv=False)
    print(f'L0H{j} V*g',' '.join(f'{x:.3f}' for x in s[:34]))
for j in [1,5]:
    s=np.linalg.svd(W['W_v.0'][j*hd:(j+1)*hd],compute_uv=False)
    print(f'L0H{j} Vraw',' '.join(f'{x:.2f}' for x in s[:34]))
```
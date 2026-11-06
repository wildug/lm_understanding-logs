```python
import numpy as np
dims=[273,21,123,307,146,51]
for l in range(4):
    Wp=W[f'W_proj.{l}']; Wo=W[f'W_o.{l}']
    print(f'layer {l}: proj row norms', {d: round(float(np.linalg.norm(Wp[d])),2) for d in dims}, 'median row', round(float(np.median(np.linalg.norm(Wp,axis=1))),2))
    print(f'          W_o row norms per head', {d: [round(float(np.linalg.norm(Wo[d,j*64:(j+1)*64])),2) for j in range(6)] for d in dims[:4]}, 'median', round(float(np.median(np.linalg.norm(Wo,axis=1))),2))
print('ln weights at these dims:')
for nm in ['ln1_w.0','ln1_b.0','ln2_w.0','ln1_w.1','ln1_b.1','ln1_w.2','ln1_w.3','ln2_w.3']:
    print(nm,{d: round(float(W[nm][d]),3) for d in dims})
```
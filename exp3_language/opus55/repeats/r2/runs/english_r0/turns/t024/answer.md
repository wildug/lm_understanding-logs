```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
for l in range(4):
    F = W[f'W_fc.{l}']; Pj = W[f'W_proj.{l}']
    nf = np.linalg.norm(F,axis=1); npj = np.linalg.norm(Pj,axis=0)
    print(f'layer {l} fc row norm pct', np.percentile(nf,[5,10,25,40,50,60,75,90,95]).round(2), ' proj col norm pct', np.percentile(npj,[5,10,25,50,75,95]).round(2))
    print('    count fc>0.6:', (nf>0.6).sum(), ' >1.0:', (nf>1.0).sum(), ' proj>0.3', (npj>0.3).sum())
```
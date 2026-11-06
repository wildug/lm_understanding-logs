```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
for k in sorted(W.keys()):
    a = W[k]
    print(k, a.shape, a.dtype, 'norm=%.3f'%np.linalg.norm(a), 'mean=%.4f std=%.4f'%(a.mean(), a.std()))
for l in range(4):
    for nm in ['ln1_w','ln1_b','ln2_w','ln2_b']:
        a = W[f'{nm}.{l}']
        print(l, nm, 'min %.3f max %.3f mean %.3f std %.3f'%(a.min(),a.max(),a.mean(),a.std()), 'top idx', np.argsort(-np.abs(a-a.mean()))[:8], a[np.argsort(-np.abs(a-a.mean()))[:8]])
for l in range(4):
    for nm in ['W_q','W_k','W_v','W_o','W_fc','W_proj']:
        s = np.linalg.svd(W[f'{nm}.{l}'], compute_uv=False)
        print(l, nm, s[:12].round(2), '...', s[[20,30,40,60,100,200]].round(2) if len(s)>200 else '')
```
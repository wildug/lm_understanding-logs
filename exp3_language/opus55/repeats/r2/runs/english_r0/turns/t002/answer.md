```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
w0 = W['ln1_w.0']
print('ln1_w.0 sorted top 60:', np.sort(w0)[::-1][:60])
print('count >0.5', (w0>0.5).sum(), '>0.3', (w0>0.3).sum(), '>0.2', (w0>0.2).sum(), '<0.05', (w0<0.05).sum())
for nm in ['W_q.0','W_k.0','W_v.0']:
    M = W[nm]*w0[None,:]
    s = np.linalg.svd(M, compute_uv=False)
    print(nm, 'scaled sv', s[:40].round(2), '...', s[40:80:4].round(3))
M = W['W_fc.0']*W['ln2_w.0'][None,:]
s = np.linalg.svd(M, compute_uv=False)
print('fc0 scaled sv', s[:60].round(2))
print(s[60:200:5].round(2))
```
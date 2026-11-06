```python
import numpy as np
lw=W['ln1_w.0']
s=np.linalg.svd(W['W_v.0'],compute_uv=False)
print('W_v.0 sv 0..60:',np.round(s[:60],3))
print('ratios s[i]/s[i+1] largest gaps at:',np.argsort(-(s[:80]/s[1:81]))[:6])
s2=np.linalg.svd(W['W_v.0']*lw,compute_uv=False); print('W_v.0*lw',np.round(s2[:60],3))
for j in range(6):
    V=W['W_v.0'][j*64:(j+1)*64]
    sv=np.linalg.svd(V,compute_uv=False); print('head',j,'V sv',np.round(sv[:40],2))
for nm in ['W_q.0','W_k.0']:
    s=np.linalg.svd(W[nm],compute_uv=False); print(nm,'gaps',np.argsort(-(s[:80]/s[1:81]))[:6], np.round(s[18:40],2))
```
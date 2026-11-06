```python
import numpy as np
w=W['ln1_w.0']
for h in [0,3]:
    s=slice(64*h,64*h+64)
    Q=W['W_q.0'][s]*w; K=W['W_k.0'][s]*w
    ev=np.linalg.eigvals(K@Q.T)
    idx=np.argsort(-np.abs(ev))
    print(h, ' '.join(f'{abs(x):.2f}@{np.degrees(np.angle(x)):.0f}' for x in ev[idx] if np.angle(x)>=0))
# random baseline eigenvalue magnitude for init-like matrices
rng=np.random.default_rng(0)
Qr=rng.normal(0,0.02,(64,384))*w; Kr=rng.normal(0,0.02,(64,384))*w
print('rand', np.round(np.sort(np.abs(np.linalg.eigvals(Kr@Qr.T)))[::-1][:5],3))
```
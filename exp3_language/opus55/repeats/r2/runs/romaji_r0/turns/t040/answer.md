```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=250)
hd=64
rng=np.random.default_rng(0)
noise=np.linalg.svd(rng.normal(0,0.017,(64,384)),compute_uv=False)
print('noise 64x384 std .017 sv top/bottom', noise[:3].round(3), noise[-3:].round(3))
for j in range(6):
    s=slice(j*hd,(j+1)*hd)
    for nm in ['W_v.0','W_q.0','W_k.0']:
        sv=np.linalg.svd(W[nm][s],compute_uv=False)
        print(f'H{j} {nm} sv', sv[:40].round(2), '... min', sv[-1].round(2))
```
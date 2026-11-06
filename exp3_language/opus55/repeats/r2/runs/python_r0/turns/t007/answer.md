```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
w=W['ln1_w.0']
Wq=W['W_q.0']*w; Wk=W['W_k.0']*w; Wv=W['W_v.0']*w; Wo=W['W_o.0']
for j in range(6):
    sv=np.linalg.svd(Wo[:,S(j)]@Wv[S(j)],compute_uv=False)
    print(f'L0H{j} OV sv:', sv[:48].round(2))
    sv2=np.linalg.svd(Wv[S(j)],compute_uv=False)
    print(f'      Wv sv:', sv2[:48].round(2))
```
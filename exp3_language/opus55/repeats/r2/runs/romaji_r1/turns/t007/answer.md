```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
w=W['ln1_w.0']
S=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
s=np.linalg.svd(S,compute_uv=False); print("raw stacked qkv L0 sv:", s[:80].round(2)); print(s[80:200:10].round(2), s[-5:].round(2))
s2=np.linalg.svd(S*w,compute_uv=False); print("ln-scaled sv:", s2[:80].round(2))
Sf=W['W_fc.0']; s3=np.linalg.svd(Sf,compute_uv=False); print("W_fc.0 sv:", s3[:80].round(2)); print(s3[80:300:20].round(2))
for l in range(1,4):
    S=np.vstack([W[f'W_q.{l}'],W[f'W_k.{l}'],W[f'W_v.{l}']])
    s=np.linalg.svd(S,compute_uv=False); print(f"L{l} qkv sv:", s[:10].round(2), s[40:200:20].round(2), s[-3:].round(2))
```
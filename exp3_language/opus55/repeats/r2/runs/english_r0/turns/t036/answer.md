```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s_ = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s_]*w[None,:], W[f'W_k.{l}'][s_]*w[None,:], W[f'W_v.{l}'][s_]*w[None,:], W[f'W_o.{l}'][:, s_]
U,s,Vt = np.linalg.svd(W['W_proj.3'], full_matrices=False)
P40 = U[:,:40]
q,k,v,o = head_mats(3,1); OV=o@v
sv = np.linalg.svd(P40.T@OV, compute_uv=False)
print('L3H1 OV projected to W_proj3 top40 sv', sv[:40].round(2))
print('ratios', (sv[:39]/sv[1:40]).round(2))
# Also: output space coords of W_proj.3 top 40 for each L3 head
for j in range(6):
    q,k,v,o = head_mats(3,j); OV=o@v
    print(j, np.linalg.svd(P40.T@OV, compute_uv=False)[:32].round(1))
```
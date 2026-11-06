```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
H=6; hd=64
def hp(l,j):
    s=slice(j*hd,(j+1)*hd); w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
# massive dims: look at ln biases magnitude
big = np.zeros(384)
for l in range(1,4):
    big += np.abs(W[f'ln1_b.{l}'])+np.abs(W[f'ln2_b.{l}'])
print('top massive dims', np.argsort(-big)[:15], np.sort(-big)[:15].round(2))
# Also outputs norms per dim from W_o.0 and W_proj.0
for nm in ['W_o.0','W_proj.0','W_o.1','W_proj.1','W_proj.2','W_proj.3','W_o.3']:
    r=np.linalg.norm(W[nm],axis=1); idx=np.argsort(-r)[:10]
    print(nm,'row norms top', idx, r[idx].round(2), 'median', np.median(r).round(2))
for nm in ['W_q.1','W_k.1','W_v.1','W_q.2','W_k.2','W_q.3','W_k.3','W_fc.1']:
    l=int(nm[-1]); w=W[f'ln1_w.{l}'] if 'fc' not in nm else W[f'ln2_w.{l}']
    c=np.linalg.norm(W[nm]*w,axis=0); idx=np.argsort(-c)[:10]
    print(nm,'col norms(with ln w) top', idx, c[idx].round(2), 'median', np.median(c).round(2))
```
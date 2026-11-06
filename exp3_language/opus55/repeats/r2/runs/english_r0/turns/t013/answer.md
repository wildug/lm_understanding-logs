```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
w0=W['ln1_w.0']
for j in [0,5,2]:
    q,k,v,o = head_mats(0,j)
    U,s,Vt = np.linalg.svd(o@v)
    for i in range(2):
        r=Vt[i]; top=np.argsort(-np.abs(r))[:10]
        print(f'L0H{j} read{i}', [(int(t), round(float(r[t]),2), round(float(w0[t]),2)) for t in top])
        u=U[:,i]; top=np.argsort(-np.abs(u))[:10]
        print(f'      write{i}', [(int(t), round(float(u[t]),2)) for t in top])
# raw (unfolded) W_v rows for head 0: which input coords have large raw weights
for l in range(4):
    for nm in ['ln1_b','ln2_b','ln1_w','ln2_w']:
        a=W[f'{nm}.{l}']; top=np.argsort(-np.abs(a-np.median(a)))[:8]
        print(nm,l,[(int(t),round(float(a[t]),2)) for t in top])
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
U,s,Vt = np.linalg.svd(o@v)
T = Vt[:40].T
for (l,j) in [(3,1),(3,5),(3,0),(2,2)]:
    qq,kk,vv,oo = head_mats(l,j)
    OV = oo@vv
    print(f'L{l}H{j} OV@T sv', np.linalg.svd(OV@T,compute_uv=False)[:40].round(2))
    print('    Wv read T enrichment %.2f' % ((np.linalg.norm(vv@T[:,:24])**2/np.linalg.norm(vv)**2)/(24/384)))
# MLP0 output to T-like? MLP0 as extended embedding: its output top sv
print('L0H2 OV sv', s[:40].round(2))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def orth(X): return np.linalg.qr(X)[0]
Sk=[]
for j in [0,1,4,5]:
    qq,kk,vv,oo = head_mats(0,j); Uu,ss,_=np.linalg.svd(oo@vv); Sk.append(Uu[:,:3]*ss[:3])
Us,ss,_=np.linalg.svd(np.concatenate(Sk,1)); print('sink sv', ss[:8]); S=Us[:,:5]
# also include ln bias directions of layer1? the special coords
Pi = np.eye(384) - S@S.T
for l in [1,2,3]:
    for j in range(6):
        q,k,v,o = head_mats(l,j)
        M = q.T@k/8
        sv_full = np.linalg.svd(M, compute_uv=False)
        Mp = M@Pi
        sv = np.linalg.svd(Mp, compute_uv=False)
        ev = np.linalg.eigvals(k@Pi@q.T)/8
        print(f'L{l}H{j} full %s | nosink %s | tr %.2f |frac kept %.2f' % (sv_full[:4], sv[:8], ev.real.sum(), np.linalg.norm(Mp)/np.linalg.norm(M)))
```
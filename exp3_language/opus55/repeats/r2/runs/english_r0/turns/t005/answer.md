```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def heads(l):
    w = W[f'ln1_w.{l}']
    res=[]
    for j in range(6):
        s = slice(64*j, 64*j+64)
        Wq = W[f'W_q.{l}'][s]*w[None,:]; Wk = W[f'W_k.{l}'][s]*w[None,:]; Wv = W[f'W_v.{l}'][s]*w[None,:]
        OV = W[f'W_o.{l}'][:, s] @ W[f'W_v.{l}'][s]   # output in residual, input pre-ln (we fold ln of its own layer below)
        OVf = W[f'W_o.{l}'][:, s] @ Wv
        res.append((Wq,Wk,Wv,OVf))
    return res
H = [heads(l) for l in range(4)]
# full QK spectra effective rank
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,OV = H[l][j]
        s = np.linalg.svd(Wq.T@Wk/8, compute_uv=False)
        pr = (s.sum()**2)/(s**2).sum()
        print(f'L{l}H{j} QK sv[0:30]', s[:30].round(2), 'PR %.1f'%pr)
```
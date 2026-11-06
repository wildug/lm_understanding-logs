```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
special=[222,78,360,72,103,254,25,197,273,136,307]
for l in [1,2,3]:
    for j in range(6):
        q,k,v,o = head_mats(l,j)
        U,s,Vt = np.linalg.svd(q.T@k/8)
        line=f'L{l}H{j}'
        for i in range(3):
            u=U[:,i]; r=Vt[i]
            line += ' | sv%.2f q-spec %.2f k-spec %.2f' % (s[i], np.linalg.norm(u[special]), np.linalg.norm(r[special]))
        # also overall fraction of QK Frobenius in special coords
        Mf = q.T@k
        fr_q = np.linalg.norm(Mf[special,:])**2/np.linalg.norm(Mf)**2
        fr_k = np.linalg.norm(Mf[:,special])**2/np.linalg.norm(Mf)**2
        line += ' || frac q-rows special %.2f, k-cols special %.2f' % (fr_q, fr_k)
        print(line)
```
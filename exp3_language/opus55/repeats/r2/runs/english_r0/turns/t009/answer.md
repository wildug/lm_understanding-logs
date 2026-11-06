```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
OVs, Ms = {}, {}
for l in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo = head_mats(l,j)
        OVs[(l,j)] = Wo@Wv; Ms[(l,j)] = Wq.T@Wk/8
def score(M, OV):
    return np.trace(M@OV)/(np.linalg.norm(M)*np.linalg.norm(OV))
# baseline std: 1/sqrt(384) approx
print('baseline ~ %.3f' % (1/np.sqrt(384)))
print('self-match tr(M)/(|M| sqrt384):')
for l in range(4):
    print(f'L{l}', [round(np.trace(Ms[(l,j)])/np.linalg.norm(Ms[(l,j)])/np.sqrt(384)*np.sqrt(384),3) for j in range(6)])
print('K-match score: rows dst head, cols src head (earlier layers)')
srcs = [(l,j) for l in range(3) for j in range(6)]
print('       ', ' '.join(f'{l}{j}  ' for l,j in srcs))
for l in [1,2,3]:
    for j in range(6):
        row = []
        for src in srcs:
            if src[0] < l: row.append('%+.2f'%score(Ms[(l,j)], OVs[src]))
            else: row.append('  .  ')
        print(f'L{l}H{j}', ' '.join(row))
```
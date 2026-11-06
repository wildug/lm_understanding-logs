```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={(l,j):headmats(l,j) for l in range(4) for j in range(6)}
E=topin(np.hstack([topin(hm[(0,1)][3]@hm[(0,1)][2],20),topin(hm[(0,5)][3]@hm[(0,5)][2],20)]).T,28)
rng=np.random.default_rng(0)
for h in [1,5,2,3]:
    OVh=hm[(0,h)][3]@hm[(0,h)][2]
    row=[]
    for l in range(1,4):
        for g in range(6):
            q,k,v,o=hm[(l,g)]
            M=E.T@(q.T@k)@OVh@E
            sv=np.linalg.svd(M,compute_uv=False)
            row.append(np.trace(M)/sv.sum())
    print(f'L0H{h} prev-info->key, current tok->query: trace ratio', ' '.join(f'{x:+.2f}' for x in row))
# baseline: same but with query = E and key = E directly (same-token matching, no composition)
row=[]
for l in range(1,4):
    for g in range(6):
        q,k,v,o=hm[(l,g)]
        M=E.T@(q.T@k)@E; sv=np.linalg.svd(M,compute_uv=False); row.append(np.trace(M)/sv.sum())
print('direct E->E matching', ' '.join(f'{x:+.2f}' for x in row))
```
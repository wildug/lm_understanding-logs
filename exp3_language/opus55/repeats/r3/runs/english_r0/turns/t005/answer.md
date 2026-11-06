```python
import numpy as np
hs=lambda j: slice(64*j,64*j+64)
def QK(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return (W[f'W_q.{l}'][s]*d).T@(W[f'W_k.{l}'][s]*d)
def OV(l,j):
    s=hs(j); d=W[f'ln1_w.{l}']; return W[f'W_o.{l}'][:,s]@(W[f'W_v.{l}'][s]*d)
def stats(M):
    ev=np.linalg.eigvals(M); a=np.abs(ev)
    return np.sum(ev.real)/np.sum(a), np.sum(ev.real)
print('induction test: eig positivity of QK_reader @ OV_writer (sumRe/sumAbs)')
for l2 in range(1,4):
    for j2 in range(6):
        A=QK(l2,j2)
        row=[]
        for l1 in range(l2):
            for j1 in range(6):
                r,_=stats(A@OV(l1,j1)); row.append(f'{l1}.{j1}:{r:+.2f}')
        print(f'L{l2}H{j2}',' '.join(row))
# raw stacked input subspace sv
St=np.vstack([W['W_q.0'],W['W_k.0'],W['W_v.0']])
print('raw stacked sv',np.round(np.linalg.svd(St,compute_uv=False)[::4],2))
```
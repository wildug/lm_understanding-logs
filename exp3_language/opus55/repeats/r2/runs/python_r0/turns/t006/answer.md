```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
rng=np.random.default_rng(0)
def subspace(M,k):
    U,s,Vt=np.linalg.svd(M); return U[:,:k]
def frac(A,Q):  # fraction of squared Frobenius norm of A's input side (A: rows x 384) lying in span Q
    return np.linalg.norm(A@Q)**2/np.linalg.norm(A)**2
k=16
subs={}
for l1 in range(3):
    q,kk,v,o=F[l1]
    for j in range(6):
        subs[f'L{l1}H{j}']=subspace(o[:,S(j)]@v[S(j)],k)
rand=np.linalg.qr(rng.standard_normal((384,k)))[0]
print('random baseline frac', k/384)
for l2 in range(1,4):
    q,kk,v,o=F[l2]
    for j2 in range(6):
        line=[]
        for name,Q in subs.items():
            if int(name[1])>=l2: continue
            line.append(f'{name}:q{frac(q[S(j2)],Q):.2f}k{frac(kk[S(j2)],Q):.2f}v{frac(v[S(j2)],Q):.2f}')
        print(f'L{l2}H{j2}',' '.join(line))
```
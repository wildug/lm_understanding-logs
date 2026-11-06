```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
q0,k0,v0,o0=F[0]
OV0={j:o0[:,S(j)]@v0[S(j)] for j in range(6)}
# token subspace from unfolded Wv of H1 (top 27) and H5
def rsv(M,k): return np.linalg.svd(M)[2][:k].T
T1=rsv(W['W_v.0'][S(1)],27); T5=rsv(W['W_v.0'][S(5)],22)
print('overlap T1,T5', np.linalg.svd(T1.T@T5,compute_uv=False).round(2))
Tu,_s,_=np.linalg.svd(np.concatenate([T1,T5],1)); T=Tu[:,:27]
rng=np.random.default_rng(1)
def score(M,T):
    A=T.T@M@T; ev=np.linalg.eigvals(A)
    return np.trace(A)/(np.linalg.norm(A)*np.sqrt(A.shape[0])), ev.real.sum()/np.abs(ev).sum(), np.linalg.norm(A)/np.linalg.norm(M)
for l in range(1,4):
    q,k,v,o=F[l]
    for j in range(6):
        QK=q[S(j)].T@k[S(j)]
        res=[]
        for pj in [1,5,2,3]:
            M=QK@OV0[pj]
            tr,ep,fr=score(M,T)
            res.append(f'prev=L0H{pj}: diag{tr:+.2f} eig{ep:+.2f} frac{fr:.2f}')
        # also direct QK on token subspace (same-token matching)
        tr,ep,fr=score(QK,T)
        print(f'L{l}H{j}', ' | '.join(res), f'|| direct QK on T: diag{tr:+.2f} eig{ep:+.2f} frac{fr:.2f}')
# random baseline
R=rng.standard_normal((384,384)); print('random', score(R,T))
```
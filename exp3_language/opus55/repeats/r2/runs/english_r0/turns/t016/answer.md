```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02 = o@v
U,s,Vt = np.linalg.svd(OV02)
T = Vt[:24].T; To = U[:,:24]
print('angles T vs To', np.linalg.svd(T.T@To,compute_uv=False).round(2))
rng=np.random.default_rng(1)
def orth(X): return np.linalg.qr(X)[0]
R1 = orth(rng.standard_normal((384,24))); R2 = orth(rng.standard_normal((384,24)))
def st(A):
    e = np.linalg.eigvals(A)
    return 'tr/|A| %+.2f  realpos %d  |A| %.3f' % (np.trace(A)/np.linalg.norm(A)/np.sqrt(A.shape[0]) * np.sqrt(A.shape[0]), (e.real>0).sum(), np.linalg.norm(A))
for (l,j) in [(3,1),(3,0),(3,4),(2,0),(1,2)]:
    qq,kk,_,_ = head_mats(l,j)
    M = qq.T@kk/8
    # Use To-coords with mapping: token t -> T coords, prev-token written as OV02 T = To diag(s) (Vt T)=To diag(s)
    # Induction matrix in "token coordinates": T^T M To diag(s)  (query current token, key prev token)
    Aind = T.T@M@To@np.diag(s[:24])
    Ass = T.T@M@T
    Aoo = To.T@M@To
    Arr = R1.T@M@R2
    Arr2 = R1.T@M@R1
    print(f'L{l}H{j} ind:', st(Aind), '| tok-tok:', st(Ass), '| prev-prev:', st(Aoo), '| R1R2:', st(Arr), '| R1R1:', st(Arr2))
```
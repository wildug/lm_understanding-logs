```python
import numpy as np, scipy.linalg as sla
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
q,k,v,o = head_mats(0,2)
OV02=o@v
U,s,Vt = np.linalg.svd(OV02)
kd=24
T = Vt[:kd].T
mats={}
for l in [1,2,3]:
    for j in range(6):
        qq,kk,_,_=head_mats(l,j); M=qq.T@kk/8
        mats[(l,j,'tt')] = T.T@M@T
        mats[(l,j,'ind')] = T.T@M@OV02@T
def offdiag_ratio(X):
    d=np.diag(X); return np.linalg.norm(X-np.diag(d))/np.linalg.norm(X)
# baseline offdiag ratio for random basis
A = mats[(3,1,'ind')]; As=(A+A.T)/2
B = -(mats[(1,2,'tt')]+mats[(1,2,'tt')].T)/2
# make B positive definite by checking eigenvalues
print('B eig', np.linalg.eigvalsh(B).round(3))
print('As eig', np.linalg.eigvalsh(As).round(3))
```
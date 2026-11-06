```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def topspace(M, k, side='right'):
    U,s,Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T if side=='right' else U[:,:k])
w0=W['ln1_w.0']; b0=W['ln1_b.0']
Wq,Wk,Wv,Wo = head_mats(0,2)
Pk = topspace(Wq.T@Wk,16,'right'); Tv = topspace(Wo@Wv,24,'right')
q3,k3,v3,o3 = head_mats(0,3)
U,s,Vt = np.linalg.svd(q3.T@k3/8)
print('L0H3 QK sv', s[:4])
for i in range(2):
    u=U[:,i]; v=Vt[i]
    print(i,'u.v %.2f'%(u@v), '|Pk u| %.2f |Tv u| %.2f |Pk v| %.2f |Tv v| %.2f'%(np.linalg.norm(Pk.T@u),np.linalg.norm(Tv.T@u),np.linalg.norm(Pk.T@v),np.linalg.norm(Tv.T@v)))
# ones direction and ln bias: in folded space, the bias enters as b; queries: q = Wq_raw (w*xhat + b). Compute bias contributions
s3=slice(192,256)
qb = W['W_q.0'][s3]@b0; kb = W['W_k.0'][s3]@b0
print('L0H3 q bias norm %.2f, k bias norm %.2f'%(np.linalg.norm(qb), np.linalg.norm(kb)))
for j in range(6):
    s_=slice(64*j,64*j+64)
    qb = W['W_q.0'][s_]@b0; kb = W['W_k.0'][s_]@b0
    Wq_,Wk_,_,_ = head_mats(0,j)
    # key-side effect of query bias: covector Wk^T qb /8
    c = Wk_.T@qb/8
    print(f'L0H{j} |qbias| %.2f |kbias| %.2f  bias-driven key covector norm %.3f  |Pk c| %.3f |Tv c| %.3f'%(np.linalg.norm(qb),np.linalg.norm(kb),np.linalg.norm(c),np.linalg.norm(Pk.T@c),np.linalg.norm(Tv.T@c)))
```
```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
w = W['ln1_w.0']
def head_mats(l,j):
    w = W[f'ln1_w.{l}']
    s = slice(64*j, 64*j+64)
    return W[f'W_q.{l}'][s]*w[None,:], W[f'W_k.{l}'][s]*w[None,:], W[f'W_v.{l}'][s]*w[None,:], W[f'W_o.{l}'][:, s]
def topspace(M, k, side='right'):
    U,s,Vt = np.linalg.svd(M, full_matrices=False)
    return (Vt[:k].T if side=='right' else U[:,:k])
def angles(A,B):
    return np.linalg.svd(A.T@B, compute_uv=False)
Wq,Wk,Wv,Wo = head_mats(0,2)
QK = Wq.T@Wk
Pq = topspace(QK,16,'left')   # query reading directions (in xhat space)
Pk = topspace(QK,16,'right')
OV = Wo@Wv
Tv = topspace(OV,24,'right')
print('cos angles Pq vs Pk', angles(Pq,Pk).round(2))
print('cos angles Pq vs Tv', angles(Pq,Tv).round(2))
print('cos angles Pk vs Tv', angles(Pk,Tv).round(2))
# other L0 heads OV input
for j in [0,1,3,4,5]:
    _,_,Wv2,Wo2 = head_mats(0,j)
    T2 = topspace(Wo2@Wv2,3,'right')
    print(f'L0H{j} OV input top3 vs Tv', angles(T2,Tv).round(2), ' vs Pk', angles(T2,Pk).round(2))
# which coordinates: weight of Tv and Pk on dims with large ln1_w
print('ln1_w.0 weighted: Tv mass on dims with w>0.5: %.2f, Pk: %.2f' % ((Tv[w>0.5]**2).sum()/Tv.shape[1], (Pk[w>0.5]**2).sum()/Pk.shape[1]))
print('frac dims w>0.5', (w>0.5).mean())
```
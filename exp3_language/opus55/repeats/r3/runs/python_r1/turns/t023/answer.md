```python
import numpy as np
hd=64
def raw(l,j):
    s=slice(j*hd,(j+1)*hd); return W[f'W_q.{l}'][s], W[f'W_k.{l}'][s], W[f'W_v.{l}'][s], W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
def topout(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return U[:,:k], S[:k]
w0=W['ln1_w.0']
q4,k4,v4,o4=raw(0,4); A4,s4=topout(o4@(v4*w0),3); print('A4 sv',s4)
w1=W['ln1_w.1']; b1=W['ln1_b.1']
for j in range(6):
    q,k,v,o=raw(1,j)
    # key-side features from A4 directions after LN1 scaling: key vector component k_A = Wk (w1 * A4[:,i])
    kA=k@(w1[:,None]*A4)   # 64 x 3
    qb=q@b1                # constant query from LN bias
    const_scores=qb@kA/8   # score per unit of A4 feature at key, from constant query
    # query-side from varying x: W_q*w1 ; how much of the query variance aligned with kA
    Qv=(q*w1)              # 64x384
    G=Qv.T@kA              # 384x3 : query residual directions that read A4-key
    print(f'L1H{j} const-query x A4-key score coefs {const_scores.round(2)}  |varying-query x A4| norms {np.linalg.norm(G,axis=0).round(2)}  |qb|={np.linalg.norm(qb):.2f}')
```
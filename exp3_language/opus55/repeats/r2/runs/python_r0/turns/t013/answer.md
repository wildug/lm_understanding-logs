```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
S=lambda j: slice(64*j,64*j+64)
def fold(l):
    w=W[f'ln1_w.{l}']
    return W[f'W_q.{l}']*w, W[f'W_k.{l}']*w, W[f'W_v.{l}']*w, W[f'W_o.{l}']
F={l:fold(l) for l in range(4)}
q0,k0,v0,o0=F[0]
def rsv(M,k): return np.linalg.svd(M)[2][:k].T
def lsv(M,k): return np.linalg.svd(M)[0][:,:k]
T1=rsv(W['W_v.0'][S(1)],27); T5=rsv(W['W_v.0'][S(5)],22)
Tu,_s,_=np.linalg.svd(np.concatenate([T1,T5],1)); T=Tu[:,:27]
def ov(A,B): 
    return np.linalg.svd(A.T@B,compute_uv=False)
for j in [1,5,2,3]:
    Pq=rsv(W['W_q.0'][S(j)],16); Pk=rsv(W['W_k.0'][S(j)],16)
    print(f'T vs L0H{j} Wq-read16', ov(T,Pq).round(2)[:10], ' Wk-read16', ov(T,Pk).round(2)[:10])
V4=rsv(o0[:,S(4)]@v0[S(4)],2)
print('T vs H4 plane', ov(T,V4).round(2))
# fraction of energy of Wq,Wk (unfolded) of H5 within T, vs random 27/384
for j in range(6):
    for nm in ['W_q','W_k','W_v']:
        A=W[nm+'.0'][S(j)]
        print(f'L0H{j} {nm} energy frac in T: {np.linalg.norm(A@T)**2/np.linalg.norm(A)**2:.2f}', end='; ')
    print()
print('random frac', 27/384)
# later heads: V energy in T (raw token subspace) and Q in T
for l in range(1,4):
    q,k,v,o=F[l]
    print(f'L{l}', ' '.join(f'H{j}:q{np.linalg.norm(q[S(j)]@T)**2/np.linalg.norm(q[S(j)])**2:.2f}/k{np.linalg.norm(k[S(j)]@T)**2/np.linalg.norm(k[S(j)])**2:.2f}/v{np.linalg.norm(v[S(j)]@T)**2/np.linalg.norm(v[S(j)])**2:.2f}' for j in range(6)))
```
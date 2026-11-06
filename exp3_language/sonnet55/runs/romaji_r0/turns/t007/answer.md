```python
import numpy as np
hd=64
def mats(l,j):
    s_=slice(j*hd,(j+1)*hd); g=W[f'ln1_w.{l}']
    return W[f'W_q.{l}'][s_]*g, W[f'W_k.{l}'][s_]*g, W[f'W_v.{l}'][s_]*g, W[f'W_o.{l}'][:,s_]
q,k,v,o=mats(0,3)
QK=q.T@k/8
U,S,Vt=np.linalg.svd(QK)
r=22
B=np.linalg.qr(np.hstack([U[:,:r],Vt[:r].T]))[0]   # basis of positional-like subspace (<=2r)
print("dim P",B.shape, "overlap of U and V subspaces:", np.linalg.norm(U[:,:r].T@Vt[:r].T)**2/r)
rng=np.random.default_rng(0)
Brand=np.linalg.qr(rng.normal(size=(384,B.shape[1])))[0]
def frac(M,Bs): return (np.linalg.norm(M@Bs)**2)/np.linalg.norm(M)**2
print("random baseline", frac(q,Brand))
for l in range(4):
    row=[]
    for j in range(6):
        q_,k_,v_,o_=mats(l,j)
        row.append("%.2f/%.2f/%.2f"%(frac(q_,B),frac(k_,B),frac(v_,B)))
    print("layer",l,"q/k/v energy in P:",row)
# also MLP0 read, W_fc.0
print("W_fc.0 in P",frac(W['W_fc.0'],B))
# P-restricted QK of each head: spectrum & fro relative
for l in range(1,4):
    for j in range(6):
        q_,k_,v_,o_=mats(l,j)
        M=B.T@(q_.T@k_/8)@B
        print(l,j,"P-restricted QK fro %.3f (full %.3f)"%(np.linalg.norm(M),np.linalg.norm(q_.T@k_/8)), "tr/nuc %.2f"%(np.trace(M)/np.linalg.svd(M,compute_uv=False).sum()))
```
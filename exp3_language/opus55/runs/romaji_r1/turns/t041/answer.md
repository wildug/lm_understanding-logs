```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
def colsp(M,r): return np.linalg.svd(M)[0][:,:r]
OV3=head(0,3)[3]@head(0,3)[2]
T=rowsp(np.vstack([head(0,3)[2],head(0,0)[2]]),24)
M0=colsp(W['W_proj.0'],40)
rng=np.random.default_rng(0)
def trace_ratio(M): return np.trace(M)/np.linalg.norm(M)
for L in [2,3]:
    for j in range(6):
        QK=head(L,j)[0].T@head(L,j)[1]/8
        res=[]
        # feature X at query, OV_{1,h} X at key (moved by layer-1 head h)
        for X,nm in [(T,'T'),(M0,'M0')]:
            vals=[]
            for h in range(6):
                OV1=head(1,h)[3]@head(1,h)[2]
                M=X.T@QK@OV1@X
                vals.append(trace_ratio(M))
            res.append(f"{nm}: "+" ".join(f"{v:5.2f}" for v in vals))
        # T at query vs OV3 T at key
        res.append(f"T/OV3: {trace_ratio(T.T@QK@OV3@T):5.2f}")
        # M0 at query vs OV3 M0? (prev position's bigram)
        res.append(f"M0/OV3M0: {trace_ratio(M0.T@QK@OV3@M0):5.2f}")
        print(f"L{L}H{j} "+" | ".join(res))
print("null sd ~", np.std([trace_ratio(rng.normal(size=(40,40))) for _ in range(500)]).round(2), "(40x40)", np.std([trace_ratio(rng.normal(size=(24,24))) for _ in range(500)]).round(2),"(24x24)")
```
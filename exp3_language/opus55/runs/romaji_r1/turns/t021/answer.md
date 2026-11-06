```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def topdir(M): return np.linalg.svd(M)[2][0]
kstar=np.linalg.svd(np.stack([topdir(head(0,j)[1])*np.sign(topdir(head(0,j)[1])@topdir(head(0,1)[1])) for j in [1,2,4]]))[2][0]
k5=topdir(head(0,5)[1])
rng=np.random.default_rng(0)
R=rng.normal(size=(384,3000)); R/=np.linalg.norm(R,axis=0)
for L in range(4):
    for j in range(6):
        Wq,Wk,Wv,Wo=head(L,j)
        b=W[f'ln1_b.{L}']; s=slice(j*hd,(j+1)*hd); q0=W[f'W_q.{L}'][s]@b
        kp=Wk.T@q0/8
        out=[]
        for nm,M in [('q',Wq),('k',Wk),('v',Wv)]:
            base=np.linalg.norm(M@R,axis=0)
            out.append(f"{nm}: k* {(np.linalg.norm(M@kstar)-base.mean())/base.std():5.1f}sd k5 {(np.linalg.norm(M@k5)-base.mean())/base.std():5.1f}sd")
        print(f"L{L}H{j} "+" | ".join(out)+f" | kp.k* {kp@kstar:6.2f} kp.k5 {kp@k5:6.2f} |kp| {np.linalg.norm(kp):.2f}")
```
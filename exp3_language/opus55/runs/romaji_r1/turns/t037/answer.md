```python
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
H=[head(0,j) for j in range(6)]
kst=np.linalg.svd(H[1][1])[2][0]
Pi=rowsp(H[5][2],2)
for j in [1,2,4,5,0]:
    Wq,Wk,Wv,Wo=H[j]; QK=Wq.T@Wk/8
    U,S,Vt=np.linalg.svd(QK)
    u,v=U[:,0],Vt[0]
    print(f"L0H{j} s1={S[0]:.3f} u.k* {u@kst:+.2f} v.k* {v@kst:+.2f} u.Pi {Pi.T@u} v.Pi {Pi.T@v}  k*QKk* {kst@QK@kst:+.4f}")
```
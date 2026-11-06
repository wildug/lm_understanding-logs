```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j):
    g=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
Wq3,Wk3,Wv3,Wo3=head(0,3); OV3=Wo3@Wv3
Wq0,Wk0,Wv0,Wo0=head(0,0)
for r in [24,28,32]:
    T=rowsp(np.vstack([Wv3,Wv0]),r)
    Wq,Wk,Wv,Wo=head(3,3); QK=Wq.T@Wk/8
    M=T.T@QK@OV3@T
    U,S,Vt=np.linalg.svd(M)
    al=np.array([U[:,k]@Vt[k] for k in range(r)])
    print(f"r={r} sv:",S.round(3))
    print("      u.v:",al)
    ev=np.linalg.eigvals(M); 
    print("      #eig with Re>0.3*max:",np.sum(ev.real>0.3*np.abs(ev).max()), " real parts sorted:",np.sort(ev.real)[::-1][:30].round(3))
```
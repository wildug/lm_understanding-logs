```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
hd=64
def head(l,j,gain=True):
    g=W[f'ln1_w.{l}'] if gain else 1.0; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*g, W[f'W_k.{l}'][s]*g, W[f'W_v.{l}'][s]*g, W[f'W_o.{l}'][:,s]
def rowsp(M,r): return np.linalg.svd(M)[2][:r].T
V3=head(0,3,False)[2]; V0=head(0,0,False)[2]
Fc=W['W_fc.0']
for r in [26,30,34]:
    c=np.linalg.svd(rowsp(V3,r).T@rowsp(V0,r),compute_uv=False); print(f"V3 vs V0 r={r}:",c)
for r in [28,34]:
    print(f"V3 vs MLP0(40) r={r}:",np.linalg.svd(rowsp(V3,r).T@rowsp(Fc,40),compute_uv=False))
    print(f"V0 vs MLP0(40) r={r}:",np.linalg.svd(rowsp(V0,r).T@rowsp(Fc,40),compute_uv=False))
# random baseline for subspace dims 30 vs 40 in 384
rng=np.random.default_rng(0)
A=np.linalg.qr(rng.normal(size=(384,30)))[0]; B=np.linalg.qr(rng.normal(size=(384,40)))[0]
print("random 30 vs 40:",np.linalg.svd(A.T@B,compute_uv=False)[:6])
```
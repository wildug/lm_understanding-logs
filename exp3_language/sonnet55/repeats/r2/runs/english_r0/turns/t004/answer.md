There is strong K-composition from L0 heads 0, 1, 4 and 5 into all layer-1 heads. L0H2 has a flat plateau of singular values, which looks like a rotation-type positional head. Next I'll look at which residual dimensions layer 0 actually reads and the subspace dimensions.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
g=W['ln1_w.0']
print("ln1_w.0 sorted desc first 60:", np.sort(g)[::-1][:60])
print("count >0.5:",(g>0.5).sum()," >0.3:",(g>0.3).sum(), " <0.1:",(g<0.1).sum())
D=np.diag(g)
R=np.vstack([W['W_q.0']@D, W['W_k.0']@D, W['W_v.0']@D])
u,s,vt=np.linalg.svd(R,full_matrices=False)
print("SV of stacked L0 qkv:", s[:70])
# per-type spectra
for nm in ['W_q.0','W_k.0','W_v.0']:
    s2=np.linalg.svd(W[nm]@D,compute_uv=False)
    print(nm, s2[:50])
# MLP0 read-space spectrum, and W_o.0 write-space
s3=np.linalg.svd(W['W_o.0'],compute_uv=False); print("W_o.0 sv", s3[:60])
# per head: QK plateau count
for l in range(4):
    Dl=np.diag(W[f'ln1_w.{l}'])
    for j in range(6):
        s_=slice(j*HD,(j+1)*HD)
        M=(W[f'W_q.{l}'][s_]@Dl).T@(W[f'W_k.{l}'][s_]@Dl)/8
        sq=np.linalg.svd(M,compute_uv=False)
        print(l,j,"QK sv[:64:4]",sq[:64:4], "n>0.5*s1:",(sq>0.5*sq[0]).sum())
```
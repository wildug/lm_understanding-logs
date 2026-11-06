I'll check whether later heads' Q/K/V read the MLP outputs, since the previous-token information may flow through the MLPs, and compare effective positional and token structure.

```python
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
HD=64
def hd(l,j):
    s=slice(j*HD,(j+1)*HD); D=np.diag(W[f'ln1_w.{l}'])
    return (W[f'W_q.{l}'][s]@D, W[f'W_k.{l}'][s]@D, W[f'W_v.{l}'][s]@D, W[f'W_o.{l}'][:,s])
def cs(A,B): return np.linalg.norm(A@B)/(np.linalg.norm(A)*np.linalg.norm(B))
print("random baseline", 1/np.sqrt(384))
for kind,idx in [('Q',0),('K',1),('V',2)]:
    print("=== %s-composition of later heads with MLP outputs (cols: proj0 proj1 proj2) and with head-sum outputs W_o"%kind)
    for lb in range(1,4):
        for jb in range(6):
            Wb=hd(lb,jb)[idx]
            row=[cs(Wb,W[f'W_proj.{la}']) for la in range(lb)]
            print("L%dH%d"%(lb,jb),np.array(row))
# MLP0 reads: energy of W_fc.0 (with ln2 gain) inputs in write spaces of L0 heads
D2=np.diag(W['ln2_w.0']); F=W['W_fc.0']@D2
print("W_fc.0 input energy fraction in each L0 head's write subspace (top-8 left sing vecs of OV), vs 8/384=0.021")
for j in range(6):
    qq,kk,vv,oo=hd(0,j); u,s,vt=np.linalg.svd(oo@vv)
    B=u[:,:8]
    print("L0H%d"%j, "%.3f"%(np.linalg.norm(F@B)**2/np.linalg.norm(F)**2), "sv top",s[:3])
# also fraction of W_fc.0 energy in token-ish T and P
print("MLP0 reads sv:",np.linalg.svd(F,compute_uv=False)[:30])
print("W_proj.0 out sv:",np.linalg.svd(W['W_proj.0'],compute_uv=False)[:30])
print("W_proj.3 out sv:",np.linalg.svd(W['W_proj.3'],compute_uv=False)[:40])
print("W_o.3 out sv:",np.linalg.svd(W['W_o.3'],compute_uv=False)[:40])
```
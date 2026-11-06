```python
import numpy as np
np.set_printoptions(linewidth=220, suppress=True, precision=2)
def heads(l):
    lw=W[f'ln1_w.{l}']; r=[]
    for j in range(6):
        s=slice(64*j,64*j+64)
        r.append((W[f'W_q.{l}'][s]*lw, W[f'W_k.{l}'][s]*lw, W[f'W_v.{l}'][s]*lw, W[f'W_o.{l}'][:,s]))
    return r
H={l:heads(l) for l in range(4)}
for j in [0,3]:
    s=np.linalg.svd(H[0][j][3]@H[0][j][2],compute_uv=False)
    print(f"L0H{j} OV sv 0-40:",s[:40]); print("   ratio s_i/s_i+1:",np.round(s[:39]/s[1:40],2))
# Pb-free version: remove positional subspace from input
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:3].T
D=[]
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+=[u[:,i] for i in range(16)]+[vt[i] for i in range(16)]
Ppos=np.linalg.svd(np.array(D).T,full_matrices=False)
print("positional QK-dir stack sv:",np.round(Ppos[1][:40],2))
Pp=Ppos[0][:,:20]
Proj=np.eye(384)-Pp@Pp.T
for j in [0,3]:
    s=np.linalg.svd(H[0][j][3]@H[0][j][2]@Proj,compute_uv=False)
    print(f"L0H{j} OV (pos-removed) sv:",s[:36])
```
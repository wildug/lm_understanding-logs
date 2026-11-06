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
Wfc=W['W_fc.0']*W['ln2_w.0']; nfc=np.linalg.norm(Wfc)/np.sqrt(384)
lw=W['ln1_w.0']
def enr(v): return np.linalg.norm(Wfc@v)/nfc
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1])
    print(f"L0H{j} sv",s[:16])
    print("  q MLP0-enr",np.round([enr(u[:,i]) for i in range(16)],2))
    print("  k MLP0-enr",np.round([enr(vt[i]) for i in range(16)],2))
    print("  cos(q,k)   ",np.round([u[:,i]@vt[i] for i in range(16)],2))
# Same for content-heads V read dirs
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][2],full_matrices=False)
    print(f"L0H{j} V sv",s[:16]); print("  V-read MLP0-enr",np.round([enr(vt[i]) for i in range(16)],2))
# generic: distribution of MLP0 enrichment across a random basis vs across top dirs of all of L0 Q/K
X=np.concatenate([H[0][j][0] for j in range(6)]+[H[0][j][1] for j in range(6)])
u,s,vt=np.linalg.svd(X,full_matrices=False)
print("L0 QK-stack sv",s[:30])
print("  MLP0-enr",np.round([enr(vt[i]) for i in range(30)],2))
```
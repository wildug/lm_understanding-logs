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
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:6].T
for j in range(6):
    QK=H[0][j][0].T@H[0][j][1]
    M=Pb.T@QK@Pb
    print(f"L0H{j} Pb6xPb6 block (rows query)\n",M)
# L0H0: SVD of QK, and where top dirs live
for j in [0,3]:
    QK=H[0][j][0].T@H[0][j][1]
    u,s,vt=np.linalg.svd(QK)
    print(f"L0H{j} sv",s[:8])
    print("  q dirs in Pb6:",np.round(np.sum((Pb.T@u[:,:6])**2,0),2)," k dirs in Pb6:",np.round(np.sum((Pb.T@vt[:6].T)**2,0),2))
    print("  cos(q_i,k_i):",np.round([u[:,i]@vt[i] for i in range(6)],2))
```
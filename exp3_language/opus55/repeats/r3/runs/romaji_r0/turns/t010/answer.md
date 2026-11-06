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
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:3].T
# positional subspace from L0H0/L0H3 QK top directions
D=[]
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+= [u[:,i]*s[i] for i in range(4)]+[vt[i]*s[i] for i in range(4)]
P=np.linalg.svd(np.array(D).T,full_matrices=False)[0][:,:6]
print("overlap P vs Pb:",np.round(np.linalg.svd(P.T@Pb,compute_uv=False),2))
S=np.linalg.svd(np.concatenate([H[0][j][3]@H[0][j][2] for j in [1,2,4,5]],1),full_matrices=False)[0][:,:3]
for l in range(1,4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]; n=np.linalg.norm(QK)
        M=P.T@QK@P
        print(f"L{l}H{j} |QK| {n:.1f} raw-pos block {np.linalg.norm(M):.2f} (sym {np.linalg.norm(M+M.T)/2:.2f} anti {np.linalg.norm(M-M.T)/2:.2f}) | S block {np.linalg.norm(S.T@QK@S):.2f}; q-reads-P x{np.linalg.norm(P.T@QK)**2/n**2*64:.2f} k-reads-P x{np.linalg.norm(QK@P)**2/n**2*64:.2f}")
```
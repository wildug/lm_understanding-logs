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
S=np.linalg.svd(np.concatenate([H[0][j][3]@H[0][j][2] for j in [1,2,4,5]],1),full_matrices=False)[0][:,:3]
D=[]
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+=[u[:,i]*s[i] for i in range(24)]+[vt[i]*s[i] for i in range(24)]
P=np.linalg.svd(np.array(D).T,full_matrices=False)[0][:,:24]
Q,_=np.linalg.qr(np.concatenate([S,P],1))
for l in range(1,4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]; t=np.linalg.norm(QK)**2
        pos=np.linalg.norm(Q.T@QK@Q)**2/t
        qpos=np.linalg.norm(Q.T@QK)**2/t; kpos=np.linalg.norm(QK@Q)**2/t
        M=S.T@QK@S
        print(f"L{l}H{j} |QK| {np.sqrt(t):5.1f} pos-pos frac {pos:.2f} (q-pos {qpos:.2f}, k-pos {kpos:.2f}) S-S antisym/sym {np.linalg.norm(M-M.T)/max(np.linalg.norm(M+M.T),1e-9):.2f} |S-S| {np.linalg.norm(M):.2f}")
```
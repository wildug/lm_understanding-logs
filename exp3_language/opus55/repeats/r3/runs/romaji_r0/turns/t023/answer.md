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
Wfc=W['W_fc.0']*W['ln2_w.0']
outs=[np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:k] for j,k in [(0,30),(3,30),(1,3),(2,3),(4,3),(5,4)]]
Qo,_=np.linalg.qr(np.concatenate(outs,1)); Pout=np.eye(384)-Qo@Qo.T
D=[]
for j in range(6):
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+=[u[:,i]*s[i] for i in range(20)]+[vt[i]*s[i] for i in range(20)]
Pp=np.linalg.svd(np.array(D).T,full_matrices=False)[0][:,:20]; Ppos=np.eye(384)-Pp@Pp.T
mats=[H[0][0][2]@Ppos,H[0][3][2]@Ppos,Wfc@Pout@Ppos]
X=np.concatenate([m/np.linalg.norm(m) for m in mats])
U,s,Vt=np.linalg.svd(X,full_matrices=False)
print("joint:",np.round(s[:34]/s[0],2))
C=Vt[:40].T
for l in range(1,4):
    for j in range(6):
        QK=H[l][j][0].T@H[l][j][1]
        A=C.T@QK@C; e=np.sort(np.linalg.eigvalsh((A+A.T)/2))
        print(f"L{l}H{j} content sym-eig (most neg 30):",np.round(e[:30],2), " max",np.round(e[-3:],2))
```
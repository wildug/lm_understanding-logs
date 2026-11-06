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
D=[]
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+=[u[:,i] for i in range(16)]+[vt[i] for i in range(16)]
Pp=np.linalg.svd(np.array(D).T,full_matrices=False)[0][:,:20]
Pb=np.linalg.svd(np.concatenate([H[0][j][2] for j in [1,2,4,5]]),full_matrices=False)[2][:3].T
Q,_=np.linalg.qr(np.concatenate([Pp,Pb],1)); Ppos=np.eye(384)-Q@Q.T
# attention-0 output dirs
outs=[np.linalg.svd(H[0][j][3]@H[0][j][2],full_matrices=False)[0][:,:k] for j,k in [(0,20),(3,20),(1,2),(2,2),(4,2),(5,3)]]
Qo,_=np.linalg.qr(np.concatenate(outs,1)); Pout=np.eye(384)-Qo@Qo.T
Wfc=W['W_fc.0']*W['ln2_w.0']
mats={'V0':H[0][0][2]@Ppos,'V3':H[0][3][2]@Ppos,'fc0':Wfc@Pout@Ppos}
for k,m in mats.items():
    s=np.linalg.svd(m,compute_uv=False); print(k,"sv:",np.round(s[:36]/s[0],2))
X=np.concatenate([m/np.linalg.norm(m) for m in mats.values()])
s=np.linalg.svd(X,compute_uv=False); print("joint:",np.round(s[:40]/s[0],3)); print("ratios:",np.round(s[:39]/s[1:40],2))
```
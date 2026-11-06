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
# positional subspace: directions of L0 Q/K (all heads) with low MLP0 enrichment
D=[]
for j in [0,3]:
    u,s,vt=np.linalg.svd(H[0][j][0].T@H[0][j][1]); D+=[u[:,i]*s[i] for i in range(24)]+[vt[i]*s[i] for i in range(24)]
U,s,_=np.linalg.svd(np.array(D).T,full_matrices=False)
enr=[np.linalg.norm(Wfc@U[:,i])/nfc for i in range(40)]
print("pos-stack sv",np.round(s[:40],2)); print("MLP0 enr",np.round(enr,2))
for npos in [12,24]:
    P=U[:,:npos]
    for j in [0,3]:
        A=P.T@(H[0][j][0].T@H[0][j][1])@P
        ev=np.linalg.eigvals(A); ev=ev[np.argsort(-np.abs(ev))]
        print(f"npos {npos} L0H{j} eig |.|",np.round(np.abs(ev[:14]),2))
        print("      phase(deg)",np.round(np.degrees(np.angle(ev[:14])),0))
```
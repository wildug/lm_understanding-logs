```python
import numpy as np
def svd(M): return np.linalg.svd(M,full_matrices=False)
g=lambda nm,j: W[nm][j*64:(j+1)*64]
U={}
for j in range(6):
    OV=W['W_o.0'][:,j*64:(j+1)*64]@g('W_v.0',j); u,s,vh=svd(OV); U[j]=(u[:,:3],s[:3])
    print('L0H%d OV top sv'%j,np.round(s[:4],2))
print('overlap of output subspaces (top3):')
for a in [0,2,3,4]:
    print(a,[np.round(np.linalg.svd(U[a][0].T@U[b][0],compute_uv=False),2).tolist() for b in [0,2,3,4]])
def QKB(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*64,(j+1)*64)
    return (W[f'W_q.{l}'][s]*lw).T@(W[f'W_k.{l}'][s]*lw)
for l in range(1,4):
    for j in range(6):
        M=QKB(l,j); out=[]
        for a in [0,2,3,4]:
            B=U[a][0][:,:2].T@M@U[a][0][:,:2]*np.outer(U[a][1][:2],U[a][1][:2])
            ev=np.linalg.eigvalsh((B+B.T)/2)
            out.append(f'H{a}:[{ev[0]:6.1f},{ev[1]:6.1f}]')
        print(f'L{l}H{j} sym eig of (OVout_a)^T QK (OVout_a) scaled:',' '.join(out))
```
```python
import numpy as np
hd=64
def headmats(l,j):
    w=W[f'ln1_w.{l}']; s=slice(j*hd,(j+1)*hd)
    return W[f'W_q.{l}'][s]*w, W[f'W_k.{l}'][s]*w, W[f'W_v.{l}'][s]*w, W[f'W_o.{l}'][:,s]
def topin(M,k):
    U,S,Vt=np.linalg.svd(M,full_matrices=False); return Vt[:k].T
hm={j:headmats(0,j) for j in range(6)}
P=topin(np.vstack([hm[1][0],hm[1][1],hm[5][0],hm[5][1]]),16)
E0=topin(np.hstack([topin(hm[1][3]@hm[1][2],20),topin(hm[5][3]@hm[5][2],20)]).T,28)
# orthogonalize E against P to get token-only part
Eo=E0-P@(P.T@E0); Eo=np.linalg.svd(Eo,full_matrices=False)[0][:,:24]
for j in range(6):
    B=hm[j][0].T@hm[j][1]
    blocks={}
    for a,A in [('P',P),('E',Eo)]:
        for b,Bs in [('P',P),('E',Eo)]:
            blk=A.T@B@Bs; blocks[a+b]=(np.linalg.norm(blk), np.linalg.svd(blk,compute_uv=False)[:4].round(2))
    print(f'L0H{j} |B|={np.linalg.norm(B):.2f}', {k:(round(float(v[0]),2),v[1].tolist()) for k,v in blocks.items()})
    OV=hm[j][3]@hm[j][2]
    print('    OV reads: P', round(float(np.linalg.norm(OV@P)**2/np.linalg.norm(OV)**2),2), 'E(tok-only)', round(float(np.linalg.norm(OV@Eo)**2/np.linalg.norm(OV)**2),2))
```
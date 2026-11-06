```python
import numpy as np
hd=64
def H(l,j):
    lw=W[f'ln1_w.{l}'];s=slice(j*hd,(j+1)*hd)
    Q=W[f'W_q.{l}'][s]*lw; K=W[f'W_k.{l}'][s]*lw; V=W[f'W_v.{l}'][s]*lw; O=W[f'W_o.{l}'][:,s]
    return Q.T@K, O@V
QK={};OV={}
for l in range(4):
    for j in range(6):
        QK[l,j],OV[l,j]=H(l,j)
# massive dims: use residual write norms
on=sum(np.linalg.norm(W[f'W_o.{l}'],axis=1)**2+np.linalg.norm(W[f'W_proj.{l}'],axis=1)**2 for l in range(4))
mass=np.argsort(-on)[:12]; print('massive dims',mass, np.round(np.sqrt(np.sort(on)[::-1][:14]),1), 'median',np.round(np.sqrt(np.median(on)),1))
P=np.eye(384); P[mass,mass]=0
print('trace(QK_B OV_A)/||.||F  (projected, massive dims removed)')
for la in range(3):
    for ja in range(6):
        row=[]
        for lb in range(la+1,4):
            for jb in range(6):
                M=P@QK[lb,jb]@P@OV[la,ja]@P
                row.append(f'{np.trace(M)/np.linalg.norm(M):5.1f}')
        print(f'L{la}H{ja} ->',' '.join(row))
print('trace(QK)/norm per head projected')
for l in range(4):
    print(l,[round(float(np.trace(P@QK[l,j]@P)/np.linalg.norm(P@QK[l,j]@P)),2) for j in range(6)], 'OV',[round(float(np.trace(P@OV[l,j]@P)/np.linalg.norm(P@OV[l,j]@P)),2) for j in range(6)])
```
```python
import numpy as np, scipy.linalg as sl
hd=64
def rd(nm,l,j): return W[f'{nm}.{l}'][j*hd:(j+1)*hd]*W[f'ln1_w.{l}']
QK=lambda l,j: rd('W_q',l,j).T@rd('W_k',l,j)
P=np.linalg.svd(np.vstack([rd('W_q',0,1),rd('W_k',0,1),rd('W_q',0,5),rd('W_k',0,5)]),full_matrices=False)[2][:14].T
M=P.T@((QK(0,1)/np.linalg.norm(QK(0,1)))+(QK(0,5)/np.linalg.norm(QK(0,5))))@P
Tm,Z=sl.schur(M,output='real')
i=0;blocks=[]
while i<14:
    if i<13 and abs(Tm[i+1,i])>1e-8: blocks.append(P@Z[:,i:i+2]); i+=2
    else: blocks.append(P@Z[:,i:i+1]); i+=1
for j in range(6):
    A=QK(0,j); r=[]
    for B in blocks:
        b=B.T@A@B
        if b.shape[0]==2:
            c=(b[0,0]+b[1,1])/2; s=(b[1,0]-b[0,1])/2
            r.append(f'{np.hypot(c,s):.2f}@{np.degrees(np.arctan2(s,c)):+.0f}')
        else: r.append(f'{b[0,0]:+.2f}')
    print(f'L0H{j}',' '.join(r))
```